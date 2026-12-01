import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { TokenisersScreen } from "../tokenisers/TokenisersScreen";
import { DatasetsScreen } from "./DatasetsScreen";

const dataset = { id: "aaaaaaaaaaaa", name: "Diary", preview: "Short preview.", files: [], skipped: [],
  train_chars: 10, val_chars: 0, created_at: "2026-11-30", source_dir: null };
const datasetUrl = "/api/datasets/" + dataset.id;
const first = datasetUrl + "/data?split=train";
const val = datasetUrl + "/data?split=val";
const next = first + "&cursor=later";
function mount(path: string) {
  fakeEventSource();
  renderWithApp(<Routes>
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
  expect(screen.getByText(/this character tokeniser gives each character on the page/i)).toBeVisible();
  expect(encoded).not.toContain("ab");
  await userEvent.click(screen.getByRole("button", { name: "Tokenise this page" }));
  expect(await screen.findByText("8 3", { selector: "pre" })).toBeVisible();
  expect(encoded).toContain("ab");
  const pieces = screen.getByRole("listbox", { name: "Token pieces on this page" });
  const selectedPiece = within(pieces).getAllByRole("option")[0]!;
  await userEvent.click(selectedPiece);
  expect(selectedPiece).toHaveAttribute("aria-selected", "true");
  const help = screen.getByRole("button", { name: "Help with Dataset split" });
  await userEvent.click(help);
  expect(screen.getByRole("region", { name: "About Dataset split" })).toBeVisible();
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
  const help = screen.getByRole("button", { name: "Help with Dataset split" });
  await userEvent.click(help);
  const panel = screen.getByRole("region", { name: "About Dataset split" });
  expect(panel).toHaveTextContent(/lower validation loss.*factual accuracy/i);
  expect(split).toHaveValue("val");
  expect(fetch.mock.calls).toHaveLength(count);
});

it("reuses the split explanations alongside the actual counts on Overview", async () => {
  fakeFetch({ [datasetUrl]: { body: dataset } });
  mount("/datasets/" + dataset.id);
  const split = within(await screen.findByRole("region", { name: "Training and validation" }));
  expect(split.getByText(/characters \(100%\)/)).toHaveTextContent("Training 10 characters (100%)");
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
