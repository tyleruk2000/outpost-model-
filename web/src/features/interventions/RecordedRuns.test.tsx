import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RecordedRuns } from "./RecordedRuns";
import { earlierMapSentence, earlierSentence, EVIDENCE, formSentence, probeSentence, strongCells, topHead, type RecordedCopying } from "./recordedEvidence";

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

  it("says what the probe read in every run, with its control and chance, and that it does not show use", () => {
    expect(probeSentence(EVIDENCE.copying)).toBe("In every run a linear probe, trained on other written pairs, named the changed letter at its own position (position 4), on every row of the residual stream, in all 400 test pairs. Its control, the same probe trained on shuffled labels, scored at most 0.058 at any site; chance is 1 in 26 (0.038). A probe that names the letter shows it can be read there by a straight cut through the vectors, not that the model uses it there.");
    const lower = { ...EVIDENCE.copying[0]!, probe: { ...EVIDENCE.copying[0]!.probe, accuracy: EVIDENCE.copying[0]!.probe.accuracy.map((row, r) => row.map((value, c) => r === 1 && c === 4 ? 0.9875 : value)) } };
    expect(probeSentence([lower, ...EVIDENCE.copying.slice(1)])).toContain("in at least 395 of 400 test pairs.");
    expect(probeSentence([])).toBeNull();
  });

  it("says how many changes further back passed, and what the map of the largest gap showed, from the record", () => {
    expect(earlierSentence(EVIDENCE.sample)).toBe("The search offers only its largest gap, which here was always a change of the last token. So the lab also checked every one-letter change of each clean prompt (a lower-case letter for another) at least 3 positions before its last: 101 of 1,325 passed every check (15 of 250 for “the kettle full”, 44 of 550 for “You write the important number” and 42 of 525 for “Being ready is not the same as”).");
    expect(earlierMapSentence(EVIDENCE.sample)).toBe("Mapped, the passing change with the largest gap, “the kettle full” against “the kettle qull” (position 11, margin gap 6.422): copying the residual stream restored 0.5 or more only at these sites: after embeddings, position 11 (1.000); after block 0, position 14 (0.904); after block 1, position 14 (0.938); after block 2, position 14 (1.010); after block 3, position 14 (1.000). So, for this one pair, inside block 0 the one position where copying restores 0.5 or more moved from 11 to 14. That is one pair on one run, chosen by its checks and not by its map; it is not a description of how the model reads prose.");
    const { earlier: _e, earlier_map: _m, ...older } = EVIDENCE.sample;
    expect(earlierSentence(older)).toBeNull();
    expect(earlierMapSentence(older)).toBeNull();
  });

  it("shows no time: the runs shared the computer with other work", () => {
    const { container } = render(<RecordedRuns />);
    expect(container.textContent).not.toMatch(/\d min\b|Training time|minutes|seconds/);
    // No mechanism is named: the design's decision 10 needs its rule to hold on the measured runs, and it does not.
    expect(container.textContent).not.toMatch(/circuit|induction|previous-token|causal tracing|the model (knows|thinks)/i);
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
    expect(screen.getByText(/That change is of the last token: .* by construction\. This map shows nothing about how the model reaches its answer; it is here because it is what the search offered\./)).toBeInTheDocument();
  });
});
