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
  expect(screen.getByRole("listbox", { name: "Token pieces on this page" })).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Next page" }));
  expect(await screen.findByText("cd", { selector: "pre" })).toBeVisible();
  expect(screen.queryByText("8 3", { selector: "pre" })).not.toBeInTheDocument();
  expect(encoded).not.toContain("cd");
});
