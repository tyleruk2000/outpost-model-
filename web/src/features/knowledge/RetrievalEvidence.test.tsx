import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { RetrievalEvidence } from "./RetrievalEvidence";
import { ids, search, snapshot } from "./testEvidence";
import type { SearchReceipt, Snapshot } from "./types";

it("gives every operand of a word-search score, including how IDF is worked out", async () => {
  renderWithApp(<RetrievalEvidence search={search as unknown as SearchReceipt} snapshot={snapshot as unknown as Snapshot}
    level="Technical" chosen={[ids.chunk]} inspected={ids.chunk} onInspect={() => {}} />);

  const table = screen.getByRole("table", { name: "BM25 term contributions" });
  expect(within(table).getByRole("rowheader", { name: "servers" })).toBeInTheDocument();
  await userEvent.click(screen.getByText("Word score formula"));
  const formula = screen.getByText(/multiply IDF by/).closest("details")!;
  expect(formula).toHaveTextContent("IDF is ln(1 + (N − n + 0.5) ÷ (n + 0.5))");
  expect(formula).toHaveTextContent("N is the number of indexed passages and n is the number of those passages that contain the word");
});
