/** The search's flow under its receipt, from the server-made receipts in searchFixture.json. */
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { RetrievalEvidence } from "./RetrievalEvidence";
import fixture from "./searchFixture.json";
import type { SearchForFlow } from "./searchFlow";
import { SearchRunFlow } from "./SearchRunFlow";
import { search, snapshot } from "./testEvidence";
import type { SearchReceipt, Snapshot } from "./types";

const receipts = fixture.receipts as unknown as Record<string, SearchForFlow>;
const drawing = () => screen.getByRole("group", { name: /^The steps this search ran: one tab stop/ });
const flow = () => drawing().closest("figure")!;
const boxes = () => within(drawing()).getAllByRole("button");

describe("SearchRunFlow", () => {
  it("draws an encoder search's steps in order, says the encodings run one after the other, and opens a step by keyboard", async () => {
    renderWithApp(<SearchRunFlow search={receipts.encoder!} />);
    expect(screen.getByText(/The question is encoded first, then the passages, one after the other in the lab’s own process; the two never run together/)).toBeInTheDocument();
    expect(boxes().map(b => b.textContent)).toEqual([
      expect.stringContaining("Open verified snapshot"), expect.stringContaining("Load encoder"), expect.stringContaining("Encode question"),
      expect.stringContaining("Encode passages"), expect.stringContaining("Score and rank"), expect.stringContaining("Fit passage map")]);
    expect(boxes()[2]).toHaveAccessibleName(/^Model call\. Encode question\. Done\. time: [\d.,]+ ms\./);
    await userEvent.tab();
    expect(boxes()[0]).toHaveFocus();
    await userEvent.keyboard("{ArrowDown}{ArrowDown}{ArrowDown}{Enter}");
    expect(boxes()[3]).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/Then splits the passages into tokens and runs the encoder on them, up to 32 at a time/)).toBeInTheDocument();
    // The table twin lists the same steps.
    expect(within(flow()).getByRole("table", { name: /as a table/ })).toHaveTextContent("the question's vector");
  });

  it("a word search: two steps, and says it encodes nothing", () => {
    renderWithApp(<SearchRunFlow search={receipts.words!} />);
    expect(screen.getByText("Word search encodes nothing: it scores the passages straight from their words.")).toBeInTheDocument();
    expect(boxes()).toHaveLength(2);
  });
});

it("the receipt keeps its timings table under the new flow", () => {
  renderWithApp(<RetrievalEvidence search={{ ...search, timings: receipts.words!.timings } as unknown as SearchReceipt}
    snapshot={snapshot as unknown as Snapshot} level="Beginner" chosen={[]} inspected="" onInspect={() => {}} />);
  expect(flow()).toBeInTheDocument();
  expect(screen.getByRole("table", { name: "Search execution timings" })).toBeInTheDocument();
});
