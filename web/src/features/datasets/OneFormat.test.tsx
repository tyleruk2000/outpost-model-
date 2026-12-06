import { screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { OneFormat, type OneFormatAnswer } from "./OneFormat";

const columns = ["text", "source", "doc", "doc_index", "position", "chars"].map(name => ({ name, type: name === "text" || name === "doc" ? "string" : "int64" }));
const answer: OneFormatAnswer = {
  columns, same_columns: true,
  datasets: [
    { id: "aaaaaaaaaaaa", name: "Mixed", private: false, file: "data/train-00000-of-00001.parquet", rows: 3, bytes: 900, sources: [
      { index: 0, type: "text", label: "Pasted note", row: { text: "The mast faces north east.\n\n", text_cut: false, source: 0, doc: "Pasted note", doc_index: 0, position: 0, chars: 28 } },
      { index: 1, type: "upload", label: "log.parquet", row: { text: "Falcon has 3 server", text_cut: false, source: 1, doc: "log.parquet", doc_index: 1, position: 0, chars: 19 } },
    ] },
    { id: "bbbbbbbbbbbb", name: "Diary", private: true, file: "data/train-00000-of-00001.parquet", rows: 1, bytes: 300, sources: [
      { index: 0, type: "text", label: "Diary", row: { text: null, text_cut: false, source: 0, doc: "Diary", doc_index: 0, position: 0, chars: 13 } },
    ] },
  ],
};

it("lines up a real row from each source under the same six columns", async () => {
  fakeFetch({ "/api/datasets/one-format": { body: answer } });
  renderWithApp(<OneFormat />);
  const rows = await screen.findByRole("table", { name: "One saved row per source" });
  expect(within(rows).getAllByRole("row")).toHaveLength(4);
  expect(within(rows).getByText("Falcon has 3 server")).toBeVisible();
  expect(within(rows).getByText("Hidden: this dataset is marked private.")).toBeVisible();
  expect(within(screen.getByRole("table", { name: "Columns of a saved row" })).getAllByRole("rowheader").map(cell => cell.textContent))
    .toEqual(["text", "source", "doc", "doc_index", "position", "chars"]);
  expect(screen.getByText(/All 2 datasets shown have exactly these columns/)).toBeVisible();
  expect(screen.getByRole("heading", { name: "Worked example: one row" })).toBeVisible();
  expect(screen.getByRole("list", { name: "From a source to a training batch" })).toBeVisible();
});

it("says kind and row in the singular when there is one", async () => {
  fakeFetch({ "/api/datasets/one-format": { body: { ...answer, datasets: [answer.datasets[1]] } } });
  renderWithApp(<OneFormat />);
  expect(await screen.findByText(/^1 row from 1 kind of source,/)).toBeVisible();
});

it("shows loading, then an empty state that points back to datasets", async () => {
  fakeFetch({ "/api/datasets/one-format": { body: { columns: [], same_columns: true, datasets: [] } } });
  renderWithApp(<OneFormat />);
  expect(screen.getByText(/Reading saved rows/)).toBeInTheDocument();
  expect(await screen.findByRole("heading", { name: "No saved rows yet" })).toBeVisible();
  expect(screen.getAllByRole("link", { name: "Back to datasets" }).length).toBeGreaterThan(0);
});

it("shows the error with a retry", async () => {
  fakeFetch({ "/api/datasets/one-format": { status: 500, body: { error: { code: "boom", message: "Could not read.", hint: "Try again." } } } });
  renderWithApp(<OneFormat />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Try again.");
  expect(screen.getAllByRole("button", { name: /retry|try again/i })[0]).toBeVisible();
});
