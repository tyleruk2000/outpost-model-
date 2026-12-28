import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RecordedRuns } from "./RecordedRuns";
import { EVIDENCE, formSentence, strongCells, topHead, type RecordedCopying } from "./recordedEvidence";

const run = (seed: number, mean: number[][] | null, form: RecordedCopying["form"] = "fixed") =>
  ({ ...EVIDENCE.copying[0]!, form, seed, average: { ...EVIDENCE.copying[0]!.average, resid: { rows: [], mean } } }) as RecordedCopying;

describe("the lab's own runs (section 9)", () => {
  it("says, from the record, where each form's averaged maps moved, grouping the seeds", () => {
    expect(formSentence(EVIDENCE.copying, "varying")).toBe("Varying form, seeds 0, 1 and 2 (50, 50 and 50 of 50 written pairs usable), averaged over the usable pairs: in seeds 0, 1 and 2 the one position where copying the residual stream restores 0.5 or more moved from 4 to 12 inside block 1.");
    expect(formSentence(EVIDENCE.copying, "fixed")).toBe("Fixed form, seeds 0, 1 and 2 (50, 50 and 50 of 50 written pairs usable), averaged over the usable pairs: in seed 0 the one position where copying the residual stream restores 0.5 or more moved from 4 to 12 inside block 0; in seeds 1 and 2 no block has one such position before it and a different one after it.");
  });

  it("names the moves in the order the seeds first show them, and seeds with too few pairs", () => {
    const moved = [[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]];
    const later = [[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]];
    const spread = [[0, 1, 0, 0], [0, 0.3, 0.3, 0], [0, 0, 0, 1]];
    expect(formSentence([run(0, spread), run(1, moved), run(2, later), run(3, null)], "fixed")).toBe(
      "Fixed form, seeds 0, 1, 2 and 3 (50, 50, 50 and 50 of 50 written pairs usable), averaged over the usable pairs: in seed 1 the one position where copying the residual stream restores 0.5 or more moved from 1 to 3 inside block 0; in seed 2 it moved from 1 to 2 inside block 1; in seed 0 no block has one such position before it and a different one after it; seed 3 had too few usable pairs to average.");
    expect(formSentence([run(0, spread)], "fixed")).toContain("in seed 0 no block has one position where copying the residual stream restores 0.5 or more before it and a different one after it.");
    expect(formSentence([run(0, null)], "fixed")).toMatch(/no seed had \d+ usable written pairs, so no average was drawn\.$/);
    expect(formSentence([run(0, moved)], "varying")).toBeNull();
  });

  it("picks cells by their printed value and the largest head", () => {
    expect(strongCells([[0.4996, 0.5], [0.49949, 1]])).toEqual([{ row: 0, col: 0, value: 0.4996 }, { row: 0, col: 1, value: 0.5 }, { row: 1, col: 1, value: 1 }]);
    expect(topHead([[0.1, 0.2], [1.05, -1]])).toEqual({ layer: 1, head: 0, value: 1.05 });
  });

  it("shows every recorded run and pair, labelled as the lab's own models, by keyboard-scrollable tables", () => {
    render(<RecordedRuns />);
    expect(screen.getByText(/They are different models from the one chosen in section 1\. One run is one run/)).toBeInTheDocument();
    const runs = within(screen.getByRole("region", { name: "The lab's own copying-task runs" })).getAllByRole("row");
    expect(runs).toHaveLength(1 + EVIDENCE.copying.length);
    expect(within(runs[1]!).getByText("after embeddings, letter 4 (changed) (position 4): 1.000; after block 0, copy 3 (position 12): 1.000; after block 1, copy 3 (position 12): 1.000")).toBeInTheDocument();
    const pairs = within(screen.getByRole("region", { name: "Pairs on the Small sample run" })).getAllByRole("row");
    expect(pairs).toHaveLength(1 + EVIDENCE.sample.pairs.length);
    expect(screen.getByText(/Mapped with the first offered corrupted prompt, “the kettle ful ” \(margin gap 10\.707\)/)).toBeInTheDocument();
    expect(screen.getByText(/That change is of the last token: .* by construction, and the map shows nothing more\./)).toBeInTheDocument();
  });
});
