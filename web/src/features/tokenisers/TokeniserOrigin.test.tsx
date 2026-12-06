import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it } from "vitest";
import type { Merge, Token } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { TokenisersScreen } from "./TokenisersScreen";

const id = "cccccccccccc", datasetId = "dddddddddddd";
const detail = "/tokenisers/" + id;
const tokeniserUrl = "/api" + detail;
const datasetUrl = "/api/datasets/" + datasetId;
const vocab = tokeniserUrl + "/vocab?with_revision=true";
const merges = tokeniserUrl + "/merges?with_revision=true";
const encode = "POST " + tokeniserUrl + "/encode?with_revision=true";
const search = "POST " + datasetUrl + "/search";
const checkFit = "POST " + tokeniserUrl + "/fitting-input/verify";
const excerpt = "A🌙";
const firstPage = datasetUrl + "/data?split=train&with_origin=true";
const sourcePage = { body: { text: excerpt, start: 0, next: null } };
const dataset = { id: datasetId, name: "Field notes", preview: "An example from the field.", files: [], skipped: [],
  train_chars: 4, val_chars: 0, created_at: "2026-11-30", source_dir: null,
  sources: [{ label: "Shared note.txt" }, { label: "Shared note.txt" }] };
const info = { id, dataset_id: datasetId, type: "char", vocab_size: 5, status: "ready", created_at: "2026-11-30", error: null };
const saved = [{ id: 0, text: "�" }, { id: 1, text: "A" }, { id: 2, text: "a" }, { id: 3, text: "🌙" }, { id: 4, text: " " }];

function encoded(init?: RequestInit, revision = "saved") {
  const { text } = JSON.parse(String(init?.body)) as { text: string };
  const tokens = Array.from(text, character => saved.find(token => token.id !== 0 && token.text === character) ?? saved[0]!);
  return { body: { revision, tokens, unknown: tokens.flatMap((token, index) => token.id === 0 ? [index] : []) } };
}

function mount(routes: FakeRoutes) {
  const fetch = fakeFetch({ [tokeniserUrl]: { body: info }, [datasetUrl]: { body: dataset },
    [vocab]: { body: { revision: "saved", tokens: saved } }, [encode]: encoded, ...routes });
  return { fetch, ...renderWithApp(<Routes><Route path="/tokenisers/*" element={<TokenisersScreen />} /></Routes>, { path: detail }) };
}

function inspector() {
  return within(screen.getByRole("region", { name: "Inspect a piece" }));
}

/** The fitting check sits in a disclosure after Try it; opening it is the one action a person takes. */
function openCheck() {
  const disclosure = screen.getByText("Check the training text has not changed since fitting").closest("details")!;
  if (!disclosure.open) act(() => { disclosure.open = true; });
}

function fittingInput() {
  openCheck();
  return within(screen.getByRole("region", { name: "Saved fitting input" }));
}

function fittingButton() {
  return fittingInput().getByRole("button", { name: "Verify fitting text" });
}

async function chooseNew(text: string, name: RegExp) {
  const user = userEvent.setup();
  const box = await screen.findByRole("textbox", { name: "Text to tokenise" });
  await user.clear(box);
  await user.type(box, text);
  const tokens = within(await screen.findByRole("listbox", { name: "Tokens of the text" }));
  await waitFor(() => expect(tokens.getAllByRole("option")).toHaveLength(1));
  expectEveryControlExplained();
  await user.click(tokens.getByRole("option", { name }));
}

beforeEach(fakeEventSource);

it("checks the fitted prefix only on request and keeps a current literal match separate", async () => {
  const user = userEvent.setup();
  const requests: unknown[] = [];
  const { client } = mount({
    [tokeniserUrl]: { body: { ...info, has_fitting_input: true } },
    [firstPage]: sourcePage,
    [checkFit]: init => {
      requests.push(JSON.parse(String(init?.body)));
      return { body: { status: "verified", scope: { split: "train", coverage: "capped_prefix", code_points: 4,
        utf8_bytes: 7, code_point_cap: 4 }, origins: { status: "verified", source_count: 1, document_count: 2 } } };
    },
    [search]: { body: { count: 1, exact_next: null, position_unit: "character",
      matches: [{ document: "Field notes", position: 27, before: "", match: "A", after: "" }] } },
  });
  await waitFor(() => expect(fittingButton()).toBeEnabled());
  const check = fittingButton();
  const fit = fittingInput();
  await user.click(screen.getByRole("button", { name: "View dataset as tokens" }));
  const source = within(screen.getByRole("region", { name: "Saved dataset text" }));
  expect(await source.findByText(/compares the recorded fitting input with the relevant part of this split/)).toBeVisible();
  expect(requests).toEqual([]);
  check.focus();
  await user.keyboard("{Enter}");
  expect(await fit.findByText(/matches the recorded fitting input/)).toBeVisible();
  expect(fit.getByText(/Input scope when fitted: first 4 code points.*7 UTF-8 bytes/)).toBeVisible();
  expect(fit.getByText(/2 documents from 1 source/)).toBeVisible();
  expect(source.queryByText(/did not record the original fitting text/)).not.toBeInTheDocument();
  await user.click(source.getByRole("button", { name: "Tokenise this page" }));
  expect(await source.findByText(/A token is one piece of text.*Choose a piece to highlight/)).toBeVisible();
  expect(source.getByText(/uses each ID to look up a row of weights/)).toBeVisible();
  expect(requests).toEqual([{ expected_revision: "saved", confirm_private: false }]);

  await act(() => client.invalidateQueries({ queryKey: ["tokenisers"] }));
  expect(requests).toHaveLength(1);
  expect(fit.getByText(/matches the recorded fitting input/)).toBeVisible();

  await chooseNew("A", /^A\s*1$/);
  await user.click(await inspector().findByRole("button", { name: "Find this text in the current training split" }));
  expect(await inspector().findByText(/Character offset 27/)).toBeVisible();
  expect(inspector().getByText(/Literal matches/)).toBeVisible();
  expect(inspector().queryByText(/did not record the original fitting text/)).not.toBeInTheDocument();
  expect(requests).toHaveLength(1);
});

it("requires a deliberate private check and displays changed and unavailable outcomes separately", async () => {
  const user = userEvent.setup();
  const requests: unknown[] = [];
  mount({
    [tokeniserUrl]: { body: { ...info, has_fitting_input: true, fitting_input_private: true } },
    [firstPage]: sourcePage,
    [checkFit]: init => {
      requests.push(JSON.parse(String(init?.body)));
      return { body: { status: requests.length === 1 ? "changed" : "unavailable", reason: "dataset_offline",
        scope: { split: "train", coverage: "full_split", code_points: 4, utf8_bytes: 7, code_point_cap: null } } };
    },
  });
  const confirmation = () => fittingInput().getByRole("checkbox", { name: "Confirm checking the private training text locally" });
  await screen.findByRole("region", { name: "Saved fitting input" });
  expect(fittingButton()).toBeDisabled();
  await waitFor(() => expect(confirmation()).toBeEnabled());
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "View dataset as tokens" }));
  const source = within(screen.getByRole("region", { name: "Saved dataset text" }));
  expect(await source.findByText(/compares the recorded fitting input with the relevant part of this split/)).toBeVisible();
  expect(source.queryByText(/matches the recorded fitting input/)).not.toBeInTheDocument();
  expect(requests).toEqual([]);
  const fit = fittingInput();
  const check = fittingButton();
  await user.click(confirmation());
  await user.click(check);
  expect(await fit.findByText(/differs from the recorded fitting input/)).toBeVisible();
  expect(source.queryByText(/matches the recorded fitting input/)).not.toBeInTheDocument();
  await user.click(check);
  expect(await fit.findByText(/location is offline/)).toBeVisible();
  expect(fit.queryByText(/differs from the recorded fitting input/)).not.toBeInTheDocument();
  expect(requests).toEqual(Array(2).fill({ expected_revision: "saved", confirm_private: true }));
  await user.click(confirmation());
  expect(check).toBeDisabled();
  expect(fit.queryByText(/location is offline/)).not.toBeInTheDocument();
  expect(requests).toHaveLength(2);
});

it("drops a late fitting check when the saved vocabulary revision changes", async () => {
  const user = userEvent.setup();
  let revision = "original";
  let signal: AbortSignal | null | undefined;
  let release: (() => void) | undefined;
  const requests: unknown[] = [];
  const { client } = mount({
    [tokeniserUrl]: { body: { ...info, has_fitting_input: true } },
    [vocab]: () => ({ body: { revision, tokens: saved } }),
    [checkFit]: async init => {
      requests.push(JSON.parse(String(init?.body)));
      if (requests.length === 1) {
        signal = init?.signal;
        await new Promise<void>(resolve => { release = resolve; });
      }
      return { body: { status: "unavailable", reason: "dataset_offline", scope: null } };
    },
  });
  await waitFor(() => expect(fittingButton()).toBeEnabled());
  await user.click(fittingButton());
  await waitFor(() => expect(signal?.aborted).toBe(false));
  revision = "changed";
  await act(() => client.invalidateQueries({ queryKey: ["tokenisers", id, "origin", "vocab"] }));
  await waitFor(() => expect(signal?.aborted).toBe(true));
  await act(async () => release?.());
  expect(fittingInput().queryByText(/location is offline/)).not.toBeInTheDocument();
  expect(requests).toEqual([{ expected_revision: "original", confirm_private: false }]);
  await user.click(fittingButton());
  expect(await fittingInput().findByText(/location is offline/)).toBeVisible();
  expect(requests[1]).toEqual({ expected_revision: "changed", confirm_private: false });
});

it("puts Try it first and keeps the fitting check one action away", async () => {
  mount({ [merges]: { body: { revision: "saved", merges: [] } } });
  const tryIt = await screen.findByRole("heading", { name: "Try it" });
  const summary = screen.getByText("Check the training text has not changed since fitting");
  const disclosure = summary.closest("details")!;
  expect(disclosure).not.toHaveAttribute("open");
  expect(within(disclosure).getByRole("heading", { name: "Saved fitting input" })).toBeInTheDocument();
  expect(tryIt.compareDocumentPosition(summary) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

it("explains that older saved tokenisers have no fitting record", async () => {
  const { fetch } = mount({ [firstPage]: sourcePage });
  await screen.findByText(/predates saved fitting records/);
  openCheck();
  expect(screen.getByText(/predates saved fitting records/)).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "View dataset as tokens" }));
  const source = within(screen.getByRole("region", { name: "Saved dataset text" }));
  expect(await source.findByText(/This older tokeniser has no saved fitting record/)).toBeVisible();
  expect(fetch.mock.calls.some(([url]) => String(url).includes("/fitting-input"))).toBe(false);
});

it("handles stale exact cursors with a fresh exact query and keeps only the active part", async () => {
  const requests: unknown[] = [];
  mount({
    [search]: init => {
      const body = JSON.parse(String(init?.body));
      requests.push(body);
      if ("exact_cursor" in body) return { status: 409, body: { error: { code: "search_page_changed", message: "This part changed." } } };
      return { body: { count: 1, exact_next: requests.length === 1 ? "signed.part" : null, position_unit: "character",
        matches: [{ document: "Shared note.txt", source_index: 1, doc_index: 1, position: 3, before: "", match: "A", after: "a" }] } };
    },
  });
  const user = userEvent.setup();
  await chooseNew("A", /^A\s*1$/);
  const find = "Find this text in the current training split";
  await user.click(await inspector().findByRole("button", { name: find }));
  expect(await inspector().findByText("Shared note.txt · Source 2 · Document 2")).toBeVisible();
  expect(await inspector().findByText(/Character offset 3 in the cleaned document/)).toBeVisible();
  await user.click(inspector().getByRole("button", { name: "Next search part" }));
  expect(await inspector().findByText("This part changed.")).toBeVisible();
  expect(inspector().queryByText("Shared note.txt · Source 2 · Document 2")).not.toBeInTheDocument();
  await user.click(inspector().getByRole("button", { name: "Start search again" }));
  expect(await inspector().findByText(/End of the training split/)).toBeVisible();
  expect(requests).toEqual([{ query: "A", split: "train", match_case: true },
    { query: "A", split: "train", match_case: true, exact_cursor: "signed.part" },
    { query: "A", split: "train", match_case: true }]);
});

it("clears the source occurrence on a page change, aborts it and drops a late result", async () => {
  let signal: AbortSignal | null | undefined;
  let release: (() => void) | undefined;
  const { client } = mount({
    [firstPage]: { body: { text: "🌙A", start: 0, next: "after", segments: [
      { kind: "document", source_index: 0, doc_index: 0, document: "Shared note.txt", start: 0, end: 1, document_start: 10 },
      { kind: "document", source_index: 1, doc_index: 1, document: "Shared note.txt", start: 1, end: 2, document_start: 8 },
    ] } },
    [firstPage + "&cursor=after"]: { body: { text: excerpt, start: 2, next: null, segments: [{ kind: "legacy", start: 0, end: 2 }] } },
    [search]: async init => {
      signal = init?.signal;
      await new Promise<void>(resolve => { release = resolve; });
      return { body: { count: 1, exact_next: null, position_unit: "character",
        matches: [{ document: "Should be discarded", position: 0, before: "", match: "A", after: "" }] } };
    },
  });
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: "View dataset as tokens" }));
  const viewer = within(await screen.findByRole("region", { name: "Saved dataset text" }));
  await user.selectOptions(await viewer.findByRole("combobox", { name: "Excerpt from this page" }), "1");
  expect(viewer.getByLabelText("Saved text in this excerpt")).toHaveTextContent("A");
  await user.click(viewer.getByRole("button", { name: "Tokenise this excerpt" }));
  await user.click(await viewer.findByRole("option", { name: /^A\s*1$/ }));
  expect(await inspector().findByText(/Cleaned document character 9/)).toBeVisible();
  await user.click(inspector().getByRole("button", { name: "Find this text in the current training split" }));
  await waitFor(() => expect(signal?.aborted).toBe(false));
  await user.click(viewer.getByRole("button", { name: "Next page" }));
  await waitFor(() => expect(signal?.aborted).toBe(true));
  expect(await viewer.findByLabelText("Saved text on this page")).toHaveTextContent(excerpt);
  expect(viewer.getByRole("button", { name: "Next page" })).toHaveFocus();
  act(() => release?.());
  expect(inspector().queryByText("Should be discarded")).not.toBeInTheDocument();
  await waitFor(() => expect(client.getQueriesData({ queryKey: ["datasets", datasetId, "origin", "search"] })).toEqual([]));
});

it("withholds highlights on a mismatched revision and reloads both responses on request", async () => {
  let revision = "old";
  let reads = 0;
  const answers: (string | undefined)[] = [];
  mount({
    [vocab]: () => { reads++; return { body: { revision, tokens: saved } }; },
    [encode]: init => {
      answers.push(JSON.parse(String(init?.body)).text);
      return encoded(init, "new");
    },
  });

  await chooseNew("A", /^A\s*1$/);
  expect(await inspector().findByRole("alert")).toHaveTextContent("The saved tokeniser changed. Read this piece again.");
  expect(inspector().queryByLabelText("Matching input characters")).not.toBeInTheDocument();
  expect(inspector().queryByRole("button", { name: /Find this text/ })).not.toBeInTheDocument();
  expect(screen.getByRole("option", { name: /^A\s*1$/ })).toHaveAttribute("aria-selected", "false");
  revision = "new";
  await userEvent.click(inspector().getByRole("button", { name: "Reload saved pieces" }));
  await waitFor(() => expect(reads).toBe(2));
  const fresh = within(await screen.findByRole("listbox", { name: "Tokens of the text" }));
  await userEvent.click(await fresh.findByRole("option", { name: /^A\s*1$/ }));
  expect(await inspector().findByRole("heading", { name: "Saved ID 1" })).toBeVisible();
  expect(answers.filter(text => text === "A")).toHaveLength(2);
});

it("keeps the saved vocabulary and new-text encoding usable when the dataset is disconnected", async () => {
  const { fetch } = mount({
    [datasetUrl]: { body: { ...dataset, source_availability: { connected: false, message: "The linked drive is unplugged." } } },
  });
  expect(await screen.findByText(/linked dataset is unavailable/i)).toBeVisible();
  await chooseNew("A", /^A\s*1$/);
  expect(await inspector().findByRole("heading", { name: "Saved ID 1" })).toBeVisible();
  expect(inspector().getByText("The linked dataset is unavailable for text search.")).toBeVisible();
  expect(fetch.mock.calls.some(([path]) => String(path).startsWith(datasetUrl + "/data"))).toBe(false);
  await userEvent.click(screen.getByText("Browse the saved vocabulary", { exact: true }));
  await userEvent.click(await screen.findByRole("button", { name: "Inspect vocabulary ID 2" }));
  expect(await inspector().findByRole("heading", { name: "Saved ID 2" })).toBeVisible();
  expect(inspector().queryByText("Selected in new text")).not.toBeInTheDocument();
});

it("draws one shared operand entry for a deep repeated rule and supports returning", async () => {
  const rules: Merge[] = Array.from({ length: 7936 }, (_, i) => {
    const child: Token = { id: i === 0 ? 65 : 255 + i, text: "A" };
    return { index: i, left: child, right: child, new: { id: 256 + i, text: "AA" }, count: 2 };
  });
  mount({ [tokeniserUrl]: { body: { ...info, type: "bpe", vocab_size: 8192 } },
    [vocab]: { body: { revision: "saved", tokens: rules.map(rule => rule.new) } },
    [merges]: { body: { revision: "saved", merges: rules } },
    [encode]: { body: { revision: "saved", tokens: [], unknown: [] } },
  });
  const user = userEvent.setup();
  await user.click(await screen.findByText("Browse the saved vocabulary", { exact: true }));
  await user.type(await screen.findByRole("searchbox", { name: "Find a token" }), "8191");
  expectEveryControlExplained();
  await user.click(await screen.findByRole("button", { name: "Inspect vocabulary ID 8191" }));
  expect(await inspector().findByRole("heading", { name: "Saved ID 8191" })).toBeVisible();
  expect(inspector().getByText(/First 64 UTF-8 bytes/)).toBeVisible();
  expect(inspector().getByText("Left piece")).toBeVisible();
  expect(inspector().getByText("Right piece")).toBeVisible();
  expect(inspector().getAllByRole("button", { name: /^Follow/ })).toHaveLength(1);
  await user.click(inspector().getByRole("button", { name: /Follow shared ID 8190/ }));
  expect(inspector().getByRole("heading", { name: "Saved ID 8190" })).toHaveFocus();
  await user.click(inspector().getByRole("button", { name: "Back to parent ID 8191" }));
  expect(inspector().getByRole("heading", { name: "Saved ID 8191" })).toBeVisible();
  expect(inspector().queryByRole("button", { name: /Find this text/ })).not.toBeInTheDocument();
});

it("starts with generic text for a private dataset and keeps the private preview out of the first encoding", async () => {
  const preview = "A uniquely private preview sentence.";
  const requests: string[] = [];
  mount({
    [datasetUrl]: { body: { ...dataset, preview, private: true } },
    [encode]: init => {
      requests.push(JSON.parse(String(init?.body)).text);
      return encoded(init);
    },
  });
  const box = await screen.findByRole("textbox", { name: "Text to tokenise" });
  await waitFor(() => expect(requests).toHaveLength(1));
  expect(box).toHaveValue("The quick brown fox jumps over the lazy dog.");
  expect(requests).toEqual(["The quick brown fox jumps over the lazy dog."]);
  expect(screen.queryByText(preview, { exact: true })).not.toBeInTheDocument();
});

it("labels the original source highlight while inspecting a child and restores the root label on return", async () => {
  const left = { id: 65, text: "A" };
  const right = { id: 66, text: "B" };
  const selected = { id: 256, text: "AB" };
  const rule = { index: 0, left, right, new: selected, count: 3 };
  mount({
    [tokeniserUrl]: { body: { ...info, type: "bpe", vocab_size: 257 } },
    [vocab]: { body: { revision: "saved", tokens: [left, right, selected] } },
    [merges]: { body: { revision: "saved", merges: [rule] } },
    [encode]: { body: { revision: "saved", tokens: [selected], unknown: [] } },
    [firstPage]: { body: { text: "AB", start: 0, next: null, segments: [{ kind: "legacy", start: 0, end: 2 }] } },
  });
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: "View dataset as tokens" }));
  const viewer = within(await screen.findByRole("region", { name: "Saved dataset text" }));
  await user.click(await viewer.findByRole("button", { name: "Tokenise this page" }));
  await user.click(await viewer.findByRole("option", { name: /^AB\s*256$/ }));
  expect(await inspector().findByRole("heading", { name: "Selected in the saved excerpt" })).toBeVisible();
  await user.click(inspector().getByRole("button", { name: "Follow left piece, ID 65" }));
  expect(inspector().getByRole("heading", { name: "Saved ID 65" })).toBeVisible();
  expect(inspector().getByRole("heading", { name: "Original selected piece, ID 256" })).toBeVisible();
  expect(inspector().getByLabelText("Matching input characters").querySelector("mark")).toHaveTextContent("AB");
  await user.click(inspector().getByRole("button", { name: "Back to parent ID 256" }));
  expect(inspector().getByRole("heading", { name: "Selected in the saved excerpt" })).toBeVisible();
});

it("keeps the vocabulary searchable while withholding sizes from a mismatched saved graph", async () => {
  const left = { id: 65, text: "A" };
  const right = { id: 66, text: "B" };
  const token = { id: 256, text: "AB" };
  const rule = { index: 0, left, right, new: token, count: 3 };
  let rulesRevision = "older";
  mount({
    [tokeniserUrl]: { body: { ...info, type: "bpe", vocab_size: 257 } },
    [vocab]: { body: { revision: "saved", tokens: [left, right, token] } },
    [merges]: () => ({ body: { revision: rulesRevision, merges: [rule] } }),
    [encode]: { body: { revision: "saved", tokens: [], unknown: [] } },
  });
  const user = userEvent.setup();
  await user.click(await screen.findByText("Browse the saved vocabulary", { exact: true }));
  await user.click(await screen.findByRole("button", { name: "Inspect vocabulary ID 256" }));
  expect(await inspector().findByRole("alert")).toHaveTextContent("The saved tokeniser changed.");
  expect(screen.getByText(/Byte sizes are unavailable without matching saved rules/)).toBeVisible();
  expect(screen.queryByRole("group", { name: "How ID 256 was made" })).not.toBeInTheDocument();
  rulesRevision = "saved";
  await user.click(inspector().getByRole("button", { name: "Reload saved pieces" }));
  expect(await screen.findByRole("button", { name: "2 bytes, 1 piece" })).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Inspect vocabulary ID 256" }));
  expect(await screen.findByRole("group", { name: "How ID 256 was made" })).toBeVisible();
});

it("says how to read the new-text boxes and the saved IDs beside them", async () => {
  mount({});
  await chooseNew("A", /^A\s*1$/);
  expect(screen.getByText(/Neighbouring boxes alternate between two tints to show where one ends; a different look marks an unknown piece, part of a character, or the box you chose\. ␣ marks a space/)).toBeVisible();
  expect(screen.getByText(/ID 0 is kept for any character not seen in fitting\. Known characters are numbered from 1 in Unicode code-point order, so capital letters come before small ones\./)).toBeVisible();
});
