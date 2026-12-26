import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { DatasetInfo, TokeniserInfo } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { TokenisersScreen } from "./TokenisersScreen";

/** The list's link to one tokeniser, found by where it goes: its name is the method and dataset. */
const linkTo = (id: string) => waitFor(() => {
  const link = screen.getAllByRole("link").find(one => one.getAttribute("href") === `/tokenisers/${id}`);
  if (!link) throw new Error(`No link to ${id}`);
  return link;
});

const dataset: DatasetInfo = {
  id: "dddddddddddd",
  name: "Sample",
  source_dir: null,
  files: [{ path: "sample.txt", chars: 100 }],
  skipped: [],
  train_chars: 90,
  val_chars: 10,
  created_at: "2026-11-28T10:00:00+00:00",
  preview: "# Being ready\n\nBeing ready is not the same as being afraid. A household keeps water.",
};

function tokeniser(overrides: Partial<TokeniserInfo> = {}): TokeniserInfo {
  return {
    id: "cccccccccccc",
    type: "char",
    dataset_id: "dddddddddddd",
    vocab_size: 57,
    status: "ready",
    created_at: "2026-11-28T11:00:00+00:00",
    error: null,
    ...overrides,
  };
}

const excerpts: FakeRoutes = {
  "/api/source/char_tokeniser": { body: { name: "char_tokeniser", file: "server/modellab/tokenisers/char.py", start_line: 1, code: "class CharTokeniser:" } },
  "/api/source/word_tokeniser": { body: { name: "word_tokeniser", file: "server/modellab/tokenisers/word.py", start_line: 1, code: "class WordTokeniser:" } },
  "/api/source/bpe_train": { body: { name: "bpe_train", file: "server/modellab/tokenisers/bpe.py", start_line: 1, code: "def train():" } },
  "/api/source/bpe_encode": { body: { name: "bpe_encode", file: "server/modellab/tokenisers/bpe.py", start_line: 2, code: "def _merge_pair():" } },
};

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/tokenisers/*" element={<TokenisersScreen />} />
    </Routes>,
    { path },
  );
}

const never = () => new Promise<Response>(() => undefined);

describe("Tokenisers list", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("says it is loading", () => {
    fakeFetch({ ...excerpts, "/api/tokenisers": never, "/api/datasets": { body: [dataset] } });
    renderAt("/tokenisers");
    expect(screen.getByText("Loading tokenisers…").closest("[role=status]")).toBeInTheDocument();
  });

  it("opens with what a tokeniser is for, with a concrete example (lab-sf8.2)", () => {
    fakeFetch({ ...excerpts, "/api/tokenisers": never, "/api/datasets": { body: [dataset] } });
    renderAt("/tokenisers");
    expect(screen.getByText(/^Turn a dataset’s writing/)).toHaveTextContent(
      "Turn a dataset’s writing into the numbered tokens a model reads and writes. A chat app does the same to every message before its model sees it, and turns the reply’s numbers back into text.");
  });

  it("says when there are none, and offers to make one", async () => {
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [] }, "/api/datasets": { body: [dataset] } });
    renderAt("/tokenisers");
    expect(await screen.findByRole("heading", { name: "No tokenisers yet" })).toBeInTheDocument();
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
    const methods = within(screen.getByRole("table", { name: "How tokenisers split the same text" }));
    expect(methods.getByRole("row", { name: /^Character / })).toHaveTextContent("One ID per character");
    const character = within(methods.getByRole("row", { name: /^Character / }));
    expect(character.getByRole("cell", { name: /characters in ID order/i })).toHaveTextContent(/ID 0.*unknown/);
    const bytePair = within(methods.getByRole("row", { name: /Byte-pair .* saved rule/i }));
    expect(bytePair.getByRole("cell", { name: /pairs of IDs in merge order/i })).toHaveTextContent(/count.*token.*ID/i);
    expect(methods.getByRole("row", { name: /^Whole-word / })).toHaveTextContent("unknown");
    expect(screen.getByText("Read how the tokenisers work", { selector: "summary" }).closest("details")).not.toHaveAttribute("open");
  });

  it("shows the server's error", async () => {
    fakeFetch({
      ...excerpts,
      "/api/tokenisers": { status: 500, body: { error: { code: "server_error", message: "Could not list tokenisers.", hint: "Look at the log." } } },
      "/api/datasets": { body: [dataset] },
    });
    renderAt("/tokenisers");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not list tokenisers.");
    expect(alert).toHaveTextContent("Look at the log.");
  });

  it("lists each tokeniser with its type, dataset, size and status", async () => {
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [tokeniser()] }, "/api/datasets": { body: [dataset] } });
    renderAt("/tokenisers");
    const link = await linkTo("cccccccccccc");
    // Named by its method and dataset; the short id stays beside the name.
    await waitFor(() => expect(link).toHaveAccessibleName("Character · Sample"));
    const row = link.closest("tr") as HTMLElement;
    expect(within(row).getByRole("rowheader")).toHaveTextContent("cccccc");
    expect(screen.queryByRole("columnheader", { name: "Trained on" })).not.toBeInTheDocument();
    expect(within(row).getByText("57")).toBeInTheDocument();
    expect(row).toHaveTextContent("Ready");
    await waitFor(() => expect(row).toHaveTextContent("Sample"));
  });

  it("says which control lab sent a received tokeniser, and nothing for the lab's own", async () => {
    const received = { controller: "c0".repeat(16), controller_name: "Laptop", at: "2026-12-24T10:00:00+00:00",
      tokeniser: "3".repeat(64), train: "1".repeat(64), validation: "2".repeat(64) };
    fakeFetch({ ...excerpts, "/api/datasets": { body: [dataset] }, "/api/tokenisers": { body: [
      tokeniser({ received_from: received }), tokeniser({ id: "eeeeeeeeeeee", received_from: null })] } });
    renderAt("/tokenisers");
    const sent = (await linkTo("cccccccccccc")).closest("tr") as HTMLElement;
    expect(within(sent).getByText("Received from Laptop")).toBeVisible();
    const own = (await linkTo("eeeeeeeeeeee")).closest("tr") as HTMLElement;
    expect(own).not.toHaveTextContent("Received from");
  });

  it("names a control lab that gave no name as a control lab, and wraps a long name as text", async () => {
    const name = "<b>W</b>" + "W".repeat(72);
    const mark = (controller_name: string) => ({ controller: "c0".repeat(16), controller_name, at: "2026-12-24T10:00:00+00:00",
      tokeniser: "3".repeat(64), train: "1".repeat(64), validation: "2".repeat(64) });
    fakeFetch({ ...excerpts, "/api/datasets": { body: [dataset] }, "/api/tokenisers": { body: [
      tokeniser({ received_from: mark("") }), tokeniser({ id: "eeeeeeeeeeee", received_from: mark(name) })] } });
    renderAt("/tokenisers");
    const unnamed = (await linkTo("cccccccccccc")).closest("tr") as HTMLElement;
    expect(within(unnamed).getByText("Received from a control lab")).toBeVisible();
    const longRow = (await linkTo("eeeeeeeeeeee")).closest("tr") as HTMLElement;
    const long = within(longRow).getByText(`Received from ${name}`);
    expect(longRow.querySelector("b")).toBeNull();
    expect(long).toHaveClass("tokeniser-received");
  });

  it("shows a training tokeniser's progress from live events", async () => {
    fakeFetch({
      ...excerpts,
      "/api/tokenisers": { body: [tokeniser({ type: "bpe", vocab_size: 1024, status: "training" })] },
      "/api/datasets": { body: [dataset] },
    });
    renderAt("/tokenisers");
    const row = (await linkTo("cccccccccccc")).closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Training");
    act(() => {
      eventSources[0]?.emit({ type: "tokeniser.progress", tokeniser_id: "cccccccccccc", done: 320, total: 768 });
    });
    expect(row).toHaveTextContent("320 of 768 merges");
    expect(within(row).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "320");
  });

  it("shows why a tokeniser failed", async () => {
    const error = { code: "training_interrupted", message: "Training was interrupted because the lab stopped.", hint: "Make the tokeniser again." };
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [tokeniser({ type: "bpe", status: "failed", error })] }, "/api/datasets": { body: [dataset] } });
    renderAt("/tokenisers");
    const row = (await linkTo("cccccccccccc")).closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Failed");
    expect(row).toHaveTextContent("Training was interrupted because the lab stopped.");
  });

  it("returns to the empty-state opener after cancelling its draft", async () => {
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [] }, "/api/datasets": { body: [dataset] } });
    const user = userEvent.setup();
    renderAt("/tokenisers");
    await screen.findByRole("heading", { name: "No tokenisers yet" });
    await user.click(screen.getAllByRole("button", { name: "New tokeniser" })[1]!);
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getAllByRole("button", { name: "New tokeniser" })[1]).toHaveFocus();
  });

  it("brings the real example beside the method choice without starting a fit", async () => {
    const fetch = fakeFetch({ ...excerpts, "/api/tokenisers": { body: [tokeniser()] }, "/api/datasets": { body: [dataset] } });
    const user = userEvent.setup();
    renderAt("/tokenisers");
    const opener = screen.getByRole("button", { name: "New tokeniser" });
    opener.focus();
    await user.keyboard("{Enter}");
    const form = within(screen.getByRole("region", { name: "New tokeniser" }));
    expect(form.getByRole("heading", { name: "New tokeniser" })).toHaveFocus();
    expect(form.getByRole("radio", { name: "Byte-pair" })).toBeChecked();
    expect(within(form.getByRole("list", { name: "Character example tokens" })).getAllByRole("listitem")).toHaveLength(11);
    expect(within(form.getByRole("list", { name: "Whole-word example tokens" })).getAllByRole("listitem")).toHaveLength(3);
    expect(form.getByRole("list", { name: "Whole-word example tokens" })).toHaveTextContent("unknown token");
    expect(within(form.getByRole("list", { name: "Byte-pair example tokens" })).getAllByRole("listitem")).toHaveLength(5);
    expect(form.getByText(/tokeniser supplied with it/)).toHaveTextContent(/splitting rules.*IDs.*weights/);
    await user.click(form.getByRole("radio", { name: "Character" }));
    expect(form.queryByRole("spinbutton")).not.toBeInTheDocument();
    await user.click(form.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("button", { name: "New tokeniser" })).toHaveFocus();
    expect(fetch.mock.calls.filter(([, request]) => request?.method === "POST")).toEqual([]);
  });

  it("makes a byte-pair tokeniser with the chosen dataset and size, and shows it training", async () => {
    let list: TokeniserInfo[] = [];
    let posted: unknown;
    fakeFetch({
      ...excerpts,
      "/api/tokenisers": () => ({ body: list }),
      "/api/datasets": { body: [dataset] },
      "POST /api/tokenisers": (init) => {
        posted = JSON.parse(String(init?.body));
        list = [tokeniser({ id: "eeeeeeeeeeee", type: "bpe", vocab_size: 512, status: "training" })];
        return { body: list[0] };
      },
    });
    renderAt("/tokenisers");
    await userEvent.click((await screen.findAllByRole("button", { name: "New tokeniser" }))[0] as HTMLElement);
    await screen.findByRole("option", { name: /Sample/ });
    expect(screen.getByRole("radio", { name: /Byte-pair/ })).toBeChecked();
    const size = screen.getByRole("spinbutton", { name: "Vocabulary size" });
    expect(size).toHaveValue(1024);
    expectEveryControlExplained();
    await userEvent.clear(size);
    await userEvent.type(size, "512");
    await userEvent.click(screen.getByRole("button", { name: "Make tokeniser" }));
    const row = (await linkTo("eeeeeeeeeeee")).closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Training");
    expect(posted).toEqual({ dataset_id: "dddddddddddd", type: "bpe", vocab_size: 512 });
  });

  it("shows a refusal beside the form", async () => {
    fakeFetch({
      ...excerpts,
      "/api/tokenisers": { body: [] },
      "/api/datasets": { body: [dataset] },
      "POST /api/tokenisers": {
        status: 400,
        body: { error: { code: "bad_vocab_size", message: "A byte-pair vocabulary must have between 257 and 8,192 tokens, not 9,000.", hint: "Choose a size in that range." } },
      },
    });
    renderAt("/tokenisers");
    await userEvent.click((await screen.findAllByRole("button", { name: "New tokeniser" }))[0] as HTMLElement);
    await screen.findByRole("option", { name: /Sample/ });
    await userEvent.click(screen.getByRole("radio", { name: /Byte-pair/ }));
    await userEvent.click(screen.getByRole("button", { name: "Make tokeniser" }));
    const form = screen.getByRole("region", { name: "New tokeniser" });
    const alert = await within(form).findByRole("alert");
    expect(alert).toHaveTextContent("not 9,000.");
    expect(alert).toHaveTextContent("Choose a size in that range.");
  });

  it("says plainly when the only dataset's source cannot be reached, without promising it later", async () => {
    const offline = { ...dataset, status: "ready" as const, source_availability: { connected: false } };
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [] }, "/api/datasets": { body: [offline] } });
    renderAt(`/tokenisers?dataset=${dataset.id}`);
    const form = await screen.findByRole("region", { name: "New tokeniser" });
    expect(await within(form).findByText("Sample cannot be used to make a tokeniser now: its source cannot be reached.")).toBeVisible();
    // One note, not a second saying the same thing.
    expect(within(form).queryByText("No dataset can be used to make a tokeniser now.")).toBeNull();
    expect(form).not.toHaveTextContent(/ready to tokenise yet|not ready/);
    expect(within(form).getByRole("link", { name: "Sample (Source unavailable)" })).toHaveAttribute("href", `/datasets/${dataset.id}`);
    expect(form).toHaveTextContent("Reconnect the original source drive or folder to use its dataset again.");
    expect(within(form).queryByRole("combobox", { name: "Dataset" })).toBeNull();
    expect(within(form).getByRole("button", { name: "Make tokeniser" })).toBeDisabled();
  });

  it("names the asked-for dataset that cannot be used when the form chooses another", async () => {
    const offline = { ...dataset, status: "ready" as const, source_availability: { connected: false } };
    const other = { ...dataset, id: "eeeeeeeeeeee", name: "Notes" };
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [] }, "/api/datasets": { body: [offline, other] } });
    renderAt(`/tokenisers?dataset=${dataset.id}`);
    const form = await screen.findByRole("region", { name: "New tokeniser" });
    expect(await within(form).findByText("Sample cannot be used to make a tokeniser now: its source cannot be reached. Notes is chosen instead.")).toBeVisible();
    expect(within(form).getByRole("combobox", { name: "Dataset" })).toHaveValue(other.id);
    expect(form).toHaveTextContent("1 more dataset cannot be used now. Sample (Source unavailable)");
  });

  it("says when no other dataset can be used either", async () => {
    const offline = { ...dataset, status: "ready" as const, source_availability: { connected: false } };
    const building = { ...dataset, id: "eeeeeeeeeeee", name: "Notes", status: "building" as const };
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [] }, "/api/datasets": { body: [offline, building] } });
    renderAt(`/tokenisers?dataset=${dataset.id}`);
    const form = await screen.findByRole("region", { name: "New tokeniser" });
    expect(await within(form).findByText("Sample cannot be used to make a tokeniser now: its source cannot be reached. No other dataset can be used now either.")).toHaveAttribute("role", "status");
    expect(within(form).queryByText("No dataset can be used to make a tokeniser now.")).toBeNull();
    expect(within(form).getByRole("link", { name: "Notes (Building)" })).toBeVisible();
  });

  it("says when the dataset in the link cannot be found, and which is chosen instead", async () => {
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [] }, "/api/datasets": { body: [{ ...dataset, status: "ready" as const }] } });
    renderAt("/tokenisers?dataset=ffffffffffff");
    const form = await screen.findByRole("region", { name: "New tokeniser" });
    expect(await within(form).findByText("The dataset in the link cannot be found. Sample is chosen instead.")).toHaveAttribute("role", "status");
    expect(within(form).getByRole("combobox", { name: "Dataset" })).toHaveValue(dataset.id);
  });

  it("says nothing extra when the dataset in the link is the one chosen", async () => {
    fakeFetch({ ...excerpts, "/api/tokenisers": { body: [] }, "/api/datasets": { body: [{ ...dataset, status: "ready" as const }] } });
    renderAt(`/tokenisers?dataset=${dataset.id}`);
    const form = await screen.findByRole("region", { name: "New tokeniser" });
    expect(await within(form).findByRole("combobox", { name: "Dataset" })).toHaveValue(dataset.id);
    expect(within(form).queryByText(/cannot be found|cannot be used|chosen instead/)).toBeNull();
  });

  it("fits a whole-word vocabulary and lists it as ready", async () => {
    let posted: unknown;
    let list: TokeniserInfo[] = [];
    fakeFetch({
      ...excerpts,
      "/api/tokenisers": () => ({ body: list }),
      "/api/datasets": { body: [dataset] },
      "POST /api/tokenisers": init => {
        posted = JSON.parse(String(init?.body));
        list = [tokeniser({ type: "word", vocab_size: 114 })];
        return { body: list[0] };
      },
    });
    renderAt("/tokenisers");
    await userEvent.click((await screen.findAllByRole("button", { name: "New tokeniser" }))[0]!);
    await screen.findByRole("option", { name: /Sample/ });
    await userEvent.click(screen.getByRole("radio", { name: /Whole-word/ }));
    const size = screen.getByRole("spinbutton", { name: "Maximum vocabulary size" });
    expect(size).toHaveValue(1024);
    await userEvent.clear(size);
    await userEvent.type(size, "128");
    await userEvent.click(screen.getByRole("button", { name: "Make tokeniser" }));
    const row = (await linkTo("cccccccccccc")).closest("tr");
    expect(row).toHaveTextContent("Whole-word");
    expect(row).toHaveTextContent("Ready");
    expect(posted).toEqual({ dataset_id: dataset.id, type: "word", vocab_size: 128 });
  });
});

describe("Tokeniser detail", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("says it is loading", () => {
    fakeFetch({ ...excerpts, "/api/tokenisers/cccccccccccc": never });
    renderAt("/tokenisers/cccccccccccc");
    expect(screen.getByText("Loading the tokeniser…").closest("[role=status]")).toBeInTheDocument();
  });

  it("highlights the full input for an unknown whole-word token", async () => {
    fakeFetch({
      ...excerpts,
      "/api/tokenisers/cccccccccccc": { body: tokeniser({ type: "word", vocab_size: 4 }) },
      "/api/datasets/dddddddddddd": { body: { ...dataset, preview: "Hen unknown!" } },
      "/api/tokenisers/cccccccccccc/vocab?with_revision=true": { body: { revision: "saved", tokens: [{ id: 0, text: "�" }, { id: 1, text: "Hen" }, { id: 2, text: " " }, { id: 3, text: "!" }] } },
      "POST /api/tokenisers/cccccccccccc/encode?with_revision=true": {
        body: { revision: "saved", tokens: [{ id: 1, text: "Hen" }, { id: 2, text: " " }, { id: 0, text: "�" }, { id: 3, text: "!" }], unknown: [2],
          spans: [{ start: 0, end: 3 }, { start: 3, end: 4 }, { start: 4, end: 11 }, { start: 11, end: 12 }] },
      },
    });
    renderAt("/tokenisers/cccccccccccc");
    expect(await screen.findByRole("heading", { name: "Whole-word tokeniser" })).toBeInTheDocument();
    await userEvent.click(within(await screen.findByRole("listbox", { name: "Tokens of the text" })).getByRole("option", { name: /unknown token/ }));
    expect(await screen.findByRole("heading", { name: "Saved ID 0" })).toBeInTheDocument();
    expect(screen.getByLabelText("Matching input characters").querySelector("mark")).toHaveTextContent("unknown");
    expect(screen.getByText(/ID 0 for a token missing from the vocabulary/)).toBeInTheDocument();
    await userEvent.click(screen.getByText("Browse the saved vocabulary", { selector: "summary" }));
    expect(await screen.findByText("Tokens found")).toBeInTheDocument();
  });

  it("says on a received tokeniser's page which control lab sent it", async () => {
    const received = { controller: "c0".repeat(16), controller_name: "Laptop", at: "2026-12-24T10:00:00+00:00",
      tokeniser: "3".repeat(64), train: "1".repeat(64), validation: "2".repeat(64) };
    fakeFetch({ ...excerpts, "/api/tokenisers/cccccccccccc": { body: tokeniser({ status: "failed",
      error: { code: "training_failed", message: "m", hint: null }, received_from: received }) },
      "/api/datasets/dddddddddddd": { body: dataset } });
    renderAt("/tokenisers/cccccccccccc");
    const fact = (await screen.findByText("Received from", { selector: "dt" })).closest("div") as HTMLElement;
    expect(fact).toHaveTextContent("Received fromLaptop");
  });

  it("shows the server's error for a tokeniser that is not there", async () => {
    fakeFetch({
      ...excerpts,
      "/api/tokenisers/cccccccccccc": {
        status: 404,
        body: { error: { code: "tokeniser_not_found", message: "There is no tokeniser with the id 'cccccccccccc'.", hint: "Choose one from the list." } },
      },
    });
    renderAt("/tokenisers/cccccccccccc");
    expect(await screen.findByRole("alert")).toHaveTextContent("There is no tokeniser with the id 'cccccccccccc'.");
  });

  it("shows why training failed", async () => {
    const error = { code: "training_failed", message: "Training the byte-pair tokeniser failed: boom", hint: "Try making it again." };
    fakeFetch({ ...excerpts, "/api/tokenisers/cccccccccccc": { body: tokeniser({ type: "bpe", status: "failed", error }) }, "/api/datasets/dddddddddddd": { body: dataset } });
    renderAt("/tokenisers/cccccccccccc");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Training the byte-pair tokeniser failed: boom");
    expect(alert).toHaveTextContent("Try making it again.");
  });

  it("encodes a sentence from the dataset, marking unknown tokens and counting characters and tokens", async () => {
    const encodeBodies: unknown[] = [];
    fakeFetch({
      ...excerpts,
      "/api/tokenisers/cccccccccccc": { body: tokeniser() },
      "/api/datasets/dddddddddddd": { body: dataset },
      "/api/tokenisers/cccccccccccc/vocab?with_revision=true": { body: { revision: "saved", tokens: [{ id: 0, text: "�" }, { id: 1, text: "B" }] } },
      "/api/tokenisers/cccccccccccc/merges?with_revision=true": { body: { revision: "saved", merges: [] } },
      "POST /api/tokenisers/cccccccccccc/encode?with_revision=true": (init) => {
        const { text } = JSON.parse(String(init?.body)) as { text: string };
        encodeBodies.push(text);
        // One token per character; "é" is unknown.
        const tokens = [...text].map((char, index) => ({ id: char === "é" ? 0 : index + 1, text: char === "é" ? "�" : char }));
        return { body: { revision: "saved", tokens, unknown: tokens.flatMap((token, index) => (token.id === 0 ? [index] : [])) } };
      },
    });
    renderAt("/tokenisers/cccccccccccc");
    const box = await screen.findByRole("textbox", { name: "Text to tokenise" });
    expect(box).toHaveValue("Being ready is not the same as being afraid.");
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
    expect(screen.getByText("Starter sentence adapted from the linked dataset’s preview.")).toBeVisible();
    await waitFor(() => expect(encodeBodies).toContain("Being ready is not the same as being afraid."));

    await userEvent.clear(box);
    await userEvent.type(box, "Bé b");
    const strip = await screen.findByRole("listbox", { name: "Tokens of the text" });
    await waitFor(() => expect(within(strip).getAllByRole("option")).toHaveLength(4));
    expect(within(strip).getAllByRole("option")[1]).toHaveTextContent("unknown token");
    expect(within(strip).getAllByRole("option")[2]).toHaveTextContent("␣");
    expect(screen.getByText(/characters per token/)).toHaveTextContent("4 characters · 4 tokens · 1.00 characters per token · 1 unknown");
    // The counts are announced as they change.
    expect(screen.getByText(/characters per token/)).toHaveAttribute("aria-live", "polite");
  });

  it("does not send text over the server's byte limit, and says by how much it is over", async () => {
    const encodeBodies: string[] = [];
    fakeFetch({
      ...excerpts,
      "/api/tokenisers/cccccccccccc": { body: tokeniser() },
      "/api/datasets/dddddddddddd": { body: dataset },
      "/api/tokenisers/cccccccccccc/vocab?with_revision=true": { body: { revision: "saved", tokens: [{ id: 0, text: "�" }] } },
      "/api/tokenisers/cccccccccccc/merges?with_revision=true": { body: { revision: "saved", merges: [] } },
      "POST /api/tokenisers/cccccccccccc/encode?with_revision=true": (init) => {
        const { text } = JSON.parse(String(init?.body)) as { text: string };
        encodeBodies.push(text);
        return { body: { revision: "saved", tokens: [], unknown: [] } };
      },
    });
    renderAt("/tokenisers/cccccccccccc");
    const box = await screen.findByRole("textbox", { name: "Text to tokenise" });
    await waitFor(() => expect(encodeBodies.length).toBeGreaterThan(0));
    const sent = encodeBodies.length;
    // 21,846 three-byte characters: 65,538 bytes, two over the 65,536 the server takes.
    fireEvent.change(box, { target: { value: "あ".repeat(21_846) } });
    expect(await screen.findByText(/Shorten it by 2 bytes: the server takes up to 65,536 bytes/)).toBeVisible();
    expect(box).toHaveAccessibleDescription(/65,538 of 65,536 bytes/);
    await new Promise(resolve => setTimeout(resolve, 600));
    expect(encodeBodies).toHaveLength(sent);
  });

  it("lets a choice lapse when the text's new tokens arrive, and says it is updating meanwhile", async () => {
    let release: (() => void) | null = null;
    fakeFetch({
      ...excerpts,
      "/api/tokenisers/cccccccccccc": { body: tokeniser() },
      "/api/datasets/dddddddddddd": { body: dataset },
      "/api/tokenisers/cccccccccccc/vocab?with_revision=true": { body: { revision: "saved", tokens: [{ id: 4, text: "n" }] } },
      "POST /api/tokenisers/cccccccccccc/encode?with_revision=true": async (init) => {
        const { text } = JSON.parse(String(init?.body)) as { text: string };
        // The answer for new text waits until the test lets it go.
        if (text !== "Being ready is not the same as being afraid.") await new Promise<void>((resolve) => (release = resolve));
        return { body: { revision: "saved", tokens: [...text].map((char, index) => ({ id: index + 1, text: char })), unknown: [] } };
      },
    });
    renderAt("/tokenisers/cccccccccccc");
    const strip = await screen.findByRole("listbox", { name: "Tokens of the text" });
    await userEvent.click(within(strip).getAllByRole("option")[3] as HTMLElement);
    expect(within(strip).getAllByRole("option")[3]).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByRole("heading", { name: "Saved ID 4" })).toBeVisible();
    expect(screen.getByLabelText("Matching input characters").querySelector("mark")).toHaveTextContent("n");

    await userEvent.type(screen.getByRole("textbox", { name: "Text to tokenise" }), "!");
    expect(screen.getByText(/updating/)).toBeInTheDocument();
    // Once typing pauses, the new text is sent; its answer is held back until now.
    await waitFor(() => expect(release).not.toBeNull());
    act(() => release?.());
    await waitFor(() => expect(within(strip).getAllByRole("option")).toHaveLength(45));
    expect(screen.queryByText(/updating/)).not.toBeInTheDocument();
    expect(within(strip).queryByRole("option", { selected: true })).not.toBeInTheDocument();
    expect(screen.getByText(/Choose a token in the saved text/)).toBeVisible();
  });

  it("shows one progress bar while a tokeniser trains", async () => {
    fakeFetch({ ...excerpts, "/api/tokenisers/cccccccccccc": { body: tokeniser({ type: "bpe", vocab_size: 1024, status: "training" }) }, "/api/datasets/dddddddddddd": { body: dataset } });
    renderAt("/tokenisers/cccccccccccc");
    await screen.findByText("Training");
    act(() => {
      eventSources[0]?.emit({ type: "tokeniser.progress", tokeniser_id: "cccccccccccc", done: 32, total: 768 });
    });
    expect(screen.getAllByRole("progressbar")).toHaveLength(1);
    expect(screen.getByText("32 of 768 merges")).toBeInTheDocument();
  });

  it("replays byte-pair merges in the browser: single bytes at 0, the first pair joined at 1", async () => {
    const merges = [
      { index: 0, left: { id: 97, text: "a" }, right: { id: 98, text: "b" }, new: { id: 256, text: "ab" }, count: 7 },
      { index: 1, left: { id: 32, text: " " }, right: { id: 256, text: "ab" }, new: { id: 257, text: " ab" }, count: 3 },
    ];
    fakeFetch({
      ...excerpts,
      "/api/tokenisers/cccccccccccc": { body: tokeniser({ type: "bpe", vocab_size: 258 }) },
      "/api/datasets/dddddddddddd": { body: dataset },
      "/api/tokenisers/cccccccccccc/vocab?with_revision=true": { body: { revision: "saved", tokens: [{ id: 4, text: "n" }] } },
      "/api/tokenisers/cccccccccccc/merges?with_revision=true": { body: { revision: "saved", merges } },
      "POST /api/tokenisers/cccccccccccc/encode?with_revision=true": { body: { revision: "saved", tokens: [{ id: 256, text: "ab" }, { id: 257, text: " ab" }, { id: 46, text: "." }], unknown: [] } },
    });
    renderAt("/tokenisers/cccccccccccc");
    await userEvent.click(await screen.findByText("Replay the saved rules", { exact: true }));
    const replay = await screen.findByRole("region", { name: "Merge replay" });
    const slider = within(replay).getByRole("slider", { name: "Merges used" });
    expectEveryControlExplained();
    expect(slider).toHaveValue("0");
    // The replay re-tokenises whatever is in the text box.
    const box = screen.getByRole("textbox", { name: "Text to tokenise" });
    await userEvent.clear(box);
    await userEvent.type(box, "ab ab.");
    const strip = within(replay).getByRole("list", { name: "The text with the first merges" });
    const texts = () => within(strip).getAllByRole("listitem").map((item) => item.querySelector(".token__text")?.textContent);
    await waitFor(() => expect(texts()).toEqual(["a", "b", "␣", "a", "b", "."]));

    await userEvent.click(within(replay).getByRole("button", { name: "Next merge" }));
    expect(slider).toHaveValue("1");
    expect(texts()).toEqual(["ab", "␣", "ab", "."]);
    expect(replay).toHaveTextContent("seen 7 times");
  });
});
