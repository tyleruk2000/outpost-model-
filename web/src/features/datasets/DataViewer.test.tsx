import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeEventSource, fakeFetch, type Route as FakeRoute } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { TokenisersScreen } from "../tokenisers/TokenisersScreen";
import { DatasetsScreen } from "./DatasetsScreen";

const dataset = { id: "aaaaaaaaaaaa", name: "Diary", preview: "Short preview.", files: [], skipped: [],
  train_chars: 10, val_chars: 0, created_at: "2026-11-30", source_dir: null };
const datasetUrl = "/api/datasets/" + dataset.id;
const first = datasetUrl + "/data?split=train";
const val = datasetUrl + "/data?split=val";
const next = first + "&cursor=later";
const showAll = "Show all saved text";
const showPages = "Back to pages";
function mount(path: string) {
  fakeEventSource();
  return renderWithApp(<Routes>
    <Route path="/datasets/*" element={<DatasetsScreen />} />
    <Route path="/tokenisers/*" element={<TokenisersScreen />} />
  </Routes>, { path });
}

it("reads saved text beyond the preview, pages in both directions and resets on split change", async () => {
  fakeFetch({
    [datasetUrl]: { body: dataset },
    [first]: { body: { start: 0, text: "A🌙BCD", next: "later" } },
    [next]: { body: { start: 5, text: "EFGHI", next: null } },
    [val]: { body: { start: 0, text: "", next: null } },
  });
  mount("/datasets/" + dataset.id);
  await userEvent.click(await screen.findByRole("link", { name: "View data" }));
  expect(await screen.findByText("A🌙BCD")).toBeVisible();
  expect(screen.getByText(/characters 1–5/i)).toBeVisible();
  expect(screen.getByRole("button", { name: "Previous page" })).toBeDisabled();
  await userEvent.click(screen.getByRole("button", { name: "Next page" }));
  expect(await screen.findByText("EFGHI")).toBeVisible();
  expect(screen.getByText(/end of the training split/i)).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Previous page" }));
  expect(await screen.findByText("A🌙BCD")).toBeVisible();
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Dataset split" }), "val");
  expect(await screen.findByText("The validation split is empty.")).toBeVisible();
  expect(screen.queryByText("A🌙BCD")).not.toBeInTheDocument();
});

it("opens both complete saved splits on request and returns to the same validation page", async () => {
  const trainingPage = "A🌙".repeat(256);
  const trainingTail = "\n\nTraining tail ";
  const validationPage = "e\u0301".repeat(256);
  const validationTail = "\nHeld back 🌧";
  const fetch = fakeFetch({
    [datasetUrl]: { body: { ...dataset, train_chars: 528, val_chars: 524,
      sources: [{ type: "outpost_mcp", label: "Diary passage", files: 1, chars: 1052 }],
    } },
    [first]: { body: { start: 0, text: trainingPage, next: "later" } },
    [next]: { body: { start: 512, text: trainingTail, next: null } },
    [val]: { body: { start: 0, text: validationPage, next: "validation+/=" } },
    [val + "&cursor=validation%2B%2F%3D"]: { body: { start: 512, text: validationTail, next: null } },
  });
  mount("/datasets/" + dataset.id + "?view=data");
  const show = await screen.findByRole("button", { name: showAll });
  expect((await screen.findByLabelText("Saved text on this page")).textContent).toBe(trainingPage);
  expect(fetch.mock.calls.filter(([url]) => String(url).startsWith(datasetUrl + "/data?")).map(([url]) => url)).toEqual([first]);
  const split = screen.getByRole("combobox", { name: "Dataset split" });
  await userEvent.selectOptions(split, "val");
  const nextPage = screen.getByRole("button", { name: "Next page" });
  await waitFor(() => expect(nextPage).toBeEnabled());
  await userEvent.click(nextPage);
  await waitFor(() => expect(screen.getByLabelText("Saved text on this page").textContent).toBe(validationTail));
  show.focus();
  await userEvent.keyboard("{Enter}");
  const training = await screen.findByRole("region", { name: "Training text" });
  const validation = screen.getByRole("region", { name: "Validation text" });
  expect(within(training).getByLabelText("All saved training text").textContent).toBe(trainingPage + trainingTail);
  expect(within(validation).getByLabelText("All saved validation text").textContent).toBe(validationPage + validationTail);
  expect(training).toHaveTextContent("528 characters");
  expect(validation).toHaveTextContent("524 characters");
  expect(within(training).getByText(/supplies practice examples/i)).toBeVisible();
  expect(within(validation).getByText(/held back to check/i)).toBeVisible();
  expect(within(training).getByRole("button", { name: "Help with Training text" })).toBeVisible();
  const validationHelp = within(validation).getByRole("button", { name: "Help with Validation text" });
  await userEvent.click(validationHelp);
  expect(within(validation).getByRole("region", { name: "About Validation text" })).toBeVisible();
  await userEvent.keyboard("{Escape}");
  expect(screen.getByText(/the Outpost library may contain more passages/i)).toBeVisible();
  expect(screen.queryByRole("combobox", { name: "Dataset split" })).not.toBeInTheDocument();
  screen.getByRole("button", { name: showPages }).focus();
  await userEvent.keyboard("{Enter}");
  expect(screen.getByRole("button", { name: showAll })).toHaveFocus();
  expect(screen.getByRole("combobox", { name: "Dataset split" })).toHaveValue("val");
  expect(screen.getByLabelText("Saved text on this page").textContent).toBe(validationTail);
});

it("withholds both saved splits when a later page fails and runs the combined read again on retry", async () => {
  let available = false;
  const trainingPage = "a".repeat(512);
  fakeFetch({
    [datasetUrl]: { body: { ...dataset, train_chars: 513, val_chars: 0 } },
    [first]: { body: { start: 0, text: trainingPage, next: "later" } },
    [next]: () => available
      ? { body: { start: 512, text: "b", next: null } }
      : { status: 409, body: { error: { code: "data_page_changed", message: "This page no longer matches the saved split." } } },
    [val]: { body: { start: 0, text: "", next: null } },
  });
  mount("/datasets/" + dataset.id + "?view=data");
  await userEvent.click(await screen.findByRole("button", { name: showAll }));
  const viewer = within(screen.getByRole("region", { name: "Saved dataset text" }));
  const failure = await viewer.findByRole("alert");
  expect(failure).toHaveTextContent("This page no longer matches the saved split.");
  expect(screen.queryByRole("region", { name: "Training text" })).not.toBeInTheDocument();
  expect(screen.queryByRole("region", { name: "Validation text" })).not.toBeInTheDocument();
  available = true;
  await userEvent.click(within(failure).getByRole("button", { name: "Try again" }));
  expect((await screen.findByLabelText("All saved training text")).textContent).toBe(trainingPage + "b");
  expect(screen.getByRole("region", { name: "Validation text" })).toHaveTextContent("The validation split is empty.");
});

it.each([
  { reason: "an early end", page: { start: 512, text: "b", next: null } },
  { reason: "an unexpected offset", page: { start: 511, text: "bb", next: null } },
  { reason: "a repeated cursor", page: { start: 512, text: "b".repeat(512), next: "later" } },
])("refuses a page sequence with $reason", async ({ reason, page }) => {
  const fetch = fakeFetch({
    [datasetUrl]: { body: { ...dataset, train_chars: reason === "a repeated cursor" ? 1025 : 514, val_chars: 0 } },
    [first]: { body: { start: 0, text: "a".repeat(512), next: "later" } },
    [next]: { body: page },
  });
  mount("/datasets/" + dataset.id + "?view=data");
  await userEvent.click(await screen.findByRole("button", { name: showAll }));
  const viewer = within(screen.getByRole("region", { name: "Saved dataset text" }));
  expect(await viewer.findByRole("alert")).toHaveTextContent(/could not verify the complete saved text/i);
  expect(screen.queryByLabelText("All saved training text")).not.toBeInTheDocument();
  expect(fetch.mock.calls.filter(([url]) => url === next)).toHaveLength(1);
});

it.each(["close", "leave the dataset"] as const)("cancels the in-flight combined read when you %s", async (action) => {
  let signal: AbortSignal | null | undefined;
  let finish: ((value: FakeRoute) => void) | undefined;
  const fetch = fakeFetch({
    [datasetUrl]: { body: { ...dataset, train_chars: 513, val_chars: 0 } },
    [first]: { body: { start: 0, text: "a".repeat(512), next: "later" } },
    [next]: init => {
      signal = init?.signal;
      return new Promise<FakeRoute>(resolve => { finish = resolve; });
    },
    [val]: { body: { start: 0, text: "", next: null } },
  });
  const view = mount("/datasets/" + dataset.id + "?view=data");
  await userEvent.click(await screen.findByRole("button", { name: showAll }));
  expect(await screen.findByText(/reading saved text.*512 of 513 characters/i)).toBeVisible();
  expect(signal?.aborted).toBe(false);
  if (action === "close") await userEvent.click(screen.getByRole("button", { name: showPages }));
  else view.unmount();
  expect(signal?.aborted).toBe(true);
  await act(async () => { finish?.({ body: { start: 512, text: "b", next: null } }); });
  expect(fetch.mock.calls.some(([url]) => url === val)).toBe(false);
});

it("keeps normal pages and Export for datasets above the combined view limit", async () => {
  const fetch = fakeFetch({
    [datasetUrl]: { body: { ...dataset, train_chars: 100_000, val_chars: 1 } },
    [first]: { body: { start: 0, text: "a".repeat(512), next: "later" } },
  });
  mount("/datasets/" + dataset.id + "?view=data");
  expect(await screen.findByText(/whole view can show up to 100,000 characters/i)).toBeVisible();
  expect(screen.queryByRole("button", { name: showAll })).not.toBeInTheDocument();
  expect((await screen.findByLabelText("Saved text on this page")).textContent).toBe("a".repeat(512));
  expect(screen.getByRole("button", { name: "Next page" })).toBeEnabled();
  expect(screen.getByRole("link", { name: "Export" })).toBeVisible();
  expect(screen.getByRole("link", { name: "open Export" })).toHaveAttribute("href", `/datasets/${dataset.id}?view=export`);
  expect(fetch.mock.calls.filter(([url]) => String(url).startsWith(datasetUrl + "/data?")).map(([url]) => url)).toEqual([first]);
});

it("shows the saved reader’s unavailable message and can retry", async () => {
  let available = false;
  fakeFetch({ [datasetUrl]: { body: dataset }, [first]: () => available
    ? { body: { start: 0, text: "Available again", next: null } }
    : { status: 409, body: { error: { code: "source_changed", message: "The linked file has changed.", hint: "Restore the file." } } } });
  mount("/datasets/" + dataset.id + "?view=data");
  expect(await screen.findByText("The linked file has changed.")).toBeVisible();
  available = true;
  await userEvent.click(within(screen.getByText("Restore the file.").closest("[role=alert]") as HTMLElement)
    .getByRole("button", { name: "Try again" }));
  expect(await screen.findByText("Available again")).toBeVisible();
});

it("uses the open tokeniser only on request and clears its pieces when the page changes", async () => {
  const id = "bbbbbbbbbbbb", url = "/api/tokenisers/" + id;
  const encoded: string[] = [];
  const originFirst = first + "&with_origin=true";
  const originNext = originFirst + "&cursor=later";
  const calls = fakeFetch({
    [datasetUrl]: { body: dataset },
    [url]: { body: { id, type: "char", status: "ready", dataset_id: dataset.id, vocab_size: 9, created_at: "2026-11-30" } },
    [url + "/vocab?with_revision=true"]: { body: { revision: "saved", tokens: [] } },
    ["POST " + url + "/encode?with_revision=true"]: init => {
      const { text } = JSON.parse(String(init?.body));
      encoded.push(text);
      return { body: { revision: "saved", tokens: [{ id: 8, text: "a" }, { id: 3, text: "b" }], unknown: [] } };
    },
    [originFirst]: { body: { start: 0, text: "ab", next: "later" } },
    [originNext]: { body: { start: 2, text: "cd", next: null } },
  });
  mount("/tokenisers/" + id);
  const open = await screen.findByRole("button", { name: "View dataset as tokens" });
  expect(calls.mock.calls.some(([path]) => path === originFirst)).toBe(false);
  await userEvent.click(open);
  expect(await screen.findByText("ab", { selector: "pre" })).toBeVisible();
  expect(screen.queryByRole("button", { name: showAll })).not.toBeInTheDocument();
  expect(screen.getByText(/this character tokeniser gives each character on the page/i)).toBeVisible();
  expect(encoded).not.toContain("ab");
  await userEvent.click(screen.getByRole("button", { name: "Tokenise this page" }));
  expect(await screen.findByText("8 3", { selector: "pre" })).toBeVisible();
  expectEveryControlExplained();
  expect(encoded).toContain("ab");
  const pieces = screen.getByRole("listbox", { name: "Token pieces on this page" });
  const selectedPiece = within(pieces).getAllByRole("option")[0]!;
  await userEvent.click(selectedPiece);
  expect(selectedPiece).toHaveAttribute("aria-selected", "true");
  const help = screen.getByRole("button", { name: "Help with why text is held back" });
  await userEvent.click(help);
  expect(screen.getByRole("region", { name: "About why text is held back" })).toBeVisible();
  expect(selectedPiece).toHaveAttribute("aria-selected", "true");
  await userEvent.keyboard("{Escape}");
  expect(selectedPiece).toHaveAttribute("aria-selected", "true");
  await userEvent.click(screen.getByRole("button", { name: "Next page" }));
  expect(await screen.findByText("cd", { selector: "pre" })).toBeVisible();
  expect(screen.queryByText("8 3", { selector: "pre" })).not.toBeInTheDocument();
  expect(encoded).not.toContain("cd");
});

it("teaches the selected split beside the field without rereading the selected page", async () => {
  const fetch = fakeFetch({
    [datasetUrl]: { body: dataset },
    [first]: { body: { start: 0, text: "Practice text", next: null } },
    [val]: { body: { start: 0, text: "Held-back text", next: null } },
  });
  mount("/datasets/" + dataset.id + "?view=data");
  expect(await screen.findByText("Practice text", { selector: "pre" })).toBeVisible();
  const split = screen.getByRole("combobox", { name: "Dataset split" });
  expect(split).toHaveAccessibleDescription(/supplies practice examples.*learned weights/);
  await userEvent.selectOptions(split, "val");
  expect(await screen.findByText("Held-back text", { selector: "pre" })).toBeVisible();
  expect(split).toHaveAccessibleDescription(/held back.*without updating the weights/);
  const count = fetch.mock.calls.length;
  const help = screen.getByRole("button", { name: "Help with why text is held back" });
  await userEvent.click(help);
  const panel = screen.getByRole("region", { name: "About why text is held back" });
  expect(panel).toHaveTextContent(/lower validation loss.*factual accuracy/i);
  expect(split).toHaveValue("val");
  expect(fetch.mock.calls).toHaveLength(count);
});

it("reuses the split explanations alongside the actual counts on Overview", async () => {
  fakeFetch({ [datasetUrl]: { body: dataset } });
  mount("/datasets/" + dataset.id);
  const split = within(await screen.findByRole("region", { name: "Training and validation" }));
  expect(split.getByRole("row", { name: /Training 10 characters \(100%\)/ })).toHaveTextContent("supplies practice examples");
  expect(split.getByText(/supplies practice examples/)).toBeVisible();
  await userEvent.click(split.getByRole("button", { name: "Help with Training and validation" }));
  expect(split.getByRole("region", { name: "About Training and validation" })).toHaveTextContent(/lower validation loss/i);
});


it.each([
  { history: "retained import", fields: {
      sources: [{ type: "text", label: "Imported diary", files: 1, chars: 100, imported_from: "/fixtures/diary" }],
      cleaning: { steps: [] },
    }, expected: /The lab kept the split points from the imported documents/ },
  { history: "ordinary", fields: { cleaning: { steps: [] } }, expected: /The last 10% of each document/ },
  { history: "import with unavailable cleaning history", fields: {
      sources: [{ type: "text", label: "Imported diary", files: 1, chars: 100, imported_from: "/fixtures/diary" }],
    }, expected: /Cleaning history is unavailable.*cannot tell whether this build kept the imported split/ },
])("shows the saved split explanation for $history on Overview", async ({ fields, expected }) => {
  fakeFetch({ [datasetUrl]: { body: { ...dataset, ...fields, train_chars: 75, val_chars: 25, split_rule: {
    rule: "The last 10% of each document, by characters, is held back for validation.",
    seed: null, unit: "document", validation_fraction: 0.1,
  } } } });
  mount("/datasets/" + dataset.id);
  const split = within(await screen.findByRole("region", { name: "Training and validation" }));
  expect(split.getByText(expected)).toBeVisible();
});
