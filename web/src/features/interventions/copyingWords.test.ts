import { describe, expect, it } from "vitest";
import type { AverageResult, ProbeResult } from "./interventionsApi";
import {
  averageMovedSentence, averageWhereSentence, controlSentence, countSentence, placeName, readsButNotNeeded, readsSentence,
  probeAbsentSentence, readsWhereSentence, triesSentence,
} from "./copyingWords";

const LABELS = ["letter 1", "letter 2", "letter 3", "letter 4 (changed)", "letter 5", "bar", "copy 1"];
const ROWS = ["after embeddings", "after block 0", "after block 1"];

// Made-up maps for the rules, the shape of the server's (positions 0 to 6).
const COPIED = [
  [0, 0, 0, 1, 0, 0, 0],
  [0, 0, 0, 0.0004, 0, 0, 1.0012],
  [0, 0, 0, 0, 0, 0, 0.9996],
];

const probe = (accuracy: number[][], control?: number[][]): ProbeResult => ({
  accuracy, control: control ?? accuracy.map(row => row.map(() => 0.04)), chance: 1 / 26, label_position: 3,
  train: { pairs: 1500, seed: 2 }, test: { pairs: 400, seed: 3 }, steps: 300, learning_rate: 0.05, probe_seed: 0,
  control_kind: "shuffled labels", seconds: 1, position_labels: LABELS, rows: ROWS,
});

const average = (usable: number): AverageResult["average"] => ({
  seed: 1, pairs: 50, usable, min_usable: 10, written: [], position_labels: LABELS,
  resid: { kind: "resid", rows: ROWS, columns: LABELS, mean: null, p10: null, p90: null },
  heads: { kind: "heads", rows: ["block 0", "block 1"], columns: ["head 0"], mean: null, p10: null, p90: null },
});

describe("the averaged map's sentences", () => {
  it("names a place by its role and position", () => {
    expect(placeName(3, LABELS)).toBe("letter 4 (changed) (position 3)");
    expect(placeName(9, LABELS)).toBe("position 9");
  });

  it("says how many pairs passed, and that no average is drawn under the minimum", () => {
    expect(countSentence(average(48))).toBe("48 of 50 written pairs passed every check; the averages below are over those 48.");
    expect(countSentence(average(9))).toContain("only from 10 usable pairs upward (its choice), so none is drawn");
  });

  it("lists the cells whose printed mean reaches 0.5, and the largest other in size, without adding them", () => {
    const text = averageWhereSentence(COPIED, ROWS, LABELS, 48)!;
    expect(text).toContain("after embeddings, letter 4 (changed) (position 3) (1.000)");
    expect(text).toContain("after block 0, copy 1 (position 6) (1.001)");
    expect(text).toContain("after block 1, copy 1 (position 6) (1.000)");
    expect(text).toContain("the largest in size is 0.000, after block 0, letter 4 (changed) (position 3)");
    expect(text).not.toMatch(/total|sum|account/);
    expect(averageWhereSentence(null, ROWS, LABELS, 3)).toBeNull();
    expect(averageWhereSentence([[0.1, -0.3]], ["after embeddings"], LABELS, 12)).toBe(
      "On average over the 12 usable pairs, no cell restores 0.5 or more. Every other cell’s mean is smaller: the largest in size is −0.300, after embeddings, letter 2 (position 1).");
  });

  it("says the position moved only when one row reaches 0.5 at one place and the next at another", () => {
    expect(averageMovedSentence(COPIED, ROWS, LABELS)).toBe(
      "After embeddings, the mean reaches 0.5 only at letter 4 (changed) (position 3); after block 0, only at copy 1 (position 6), where it is 1.001. So, averaged over these pairs, inside block 0 the position where copying brings the answer back moved from 3 to 6.");
    // The varying form's shape: the effect stays at its own position through block 0, so the first move is in block 1.
    const later = [[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0.985, 0, 0, 0.003], [0, 0, 0, 0, 0, 0, 1]];
    expect(averageMovedSentence(later, ROWS, LABELS)).toContain("inside block 1 the position where copying brings the answer back moved from 3 to 6");
    // Two places in one row: no sentence.
    expect(averageMovedSentence([[0, 0, 0, 1, 0, 0, 0.6], [0, 0, 0, 0, 0, 0, 1]], ROWS, LABELS)).toBeNull();
    expect(averageMovedSentence(null, ROWS, LABELS)).toBeNull();
  });
});

describe("the probe's sentences", () => {
  const read = probe([
    [0.04, 0.03, 0.05, 1, 0.04, 0.03, 0.04],
    [0.04, 0.03, 0.05, 1, 0.983, 0.1, 1],
    [0.04, 0.03, 0.05, 1, 0.97, 0.1, 1],
  ]);

  it("outlines cells the probe reads where copying restores under 0.05, another position before the changed one", () => {
    const cells = readsButNotNeeded(read, COPIED);
    expect(cells.map(cell => [cell.row, cell.col])).toEqual([[1, 4], [2, 4]]);
    // Without such a cell elsewhere, the changed position comes, with what carries the letter there.
    const own = readsButNotNeeded(probe([[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]]), COPIED);
    expect(own.map(cell => [cell.row, cell.col])).toEqual([[1, 3]]);
    expect(readsSentence(own[0]!, read, true)).toBe(
      "After block 0, at letter 4 (changed) (position 3), the probe names the changed letter in 400 of 400 test pairs (1.000), yet copying that vector into the corrupted run restores 0.000 on average: copying it alone brings almost none of the answer back. This is the changed position: the letter’s own embedding is still in the stream here, carried by the residual connection.");
    expect(readsSentence(own[0]!, read, false)).not.toContain("residual connection");
    expect(readsButNotNeeded(read, null)).toEqual([]);
  });

  it("never outlines a cell the probe reads only below 0.9, or where copying restores 0.05 or more", () => {
    const cells = readsButNotNeeded(probe([[0, 0, 0, 0.89, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]]), COPIED);
    expect(cells).toEqual([]);
  });

  it("prints the right count from the accuracy and the test pairs", () => {
    const text = readsSentence({ row: 1, col: 4, accuracy: 0.9825, share: 0.0071 }, read, true);
    expect(text).toContain("in 393 of 400 test pairs (0.983)");
    expect(text).toContain("restores 0.007 on average");
  });

  it("lists where the probe reads the letter, and says the control's largest score beside chance", () => {
    expect(readsWhereSentence(probe([[0, 0, 0, 1, 0, 0, 0]]))).toBe("The probe names the changed letter in at least 0.9 of the test pairs at after embeddings, letter 4 (changed) (position 3) (1.000).");
    expect(readsWhereSentence(probe([[0, 0.5]]))).toBe("The probe names the changed letter in fewer than 0.9 of the test pairs at every site.");
    expect(controlSentence(probe([[1, 0]], [[0.0526, 0]]))).toBe(
      "The control, the same probe trained on the same vectors with the labels shuffled, scores at most 0.053 at any site; chance is 1 in 26 (0.038).");
  });
});

describe("triesSentence", () => {
  it("says the lab's own counts, and nothing when the lab has not tried the form", () => {
    const tries = { suggested: { learnt: 5, runs: 5 }, default_learning_rate: { learning_rate: 0.003, learnt: 3, runs: 9 } };
    expect(triesSentence(tries, 2.94)).toBe("In the lab’s own tries through Train, on the processor, these settings taught 5 of 5 runs to copy (at least 45 of the 50 written pairs passing). With Train’s default learning rate of 0.003 instead, 3 of 9 learnt; the others kept a validation loss near 2.94 and passed none of the written pairs.");
    expect(triesSentence({ suggested: { learnt: 0, runs: 0 }, default_learning_rate: null }, 2.94)).toBeNull();
  });
});

describe("the probe beside one pair's maps (section 6)", () => {
  it("says the share is this pair's, not an average", () => {
    const found = probe([[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0.95, 0, 0], [0, 0, 0, 0, 0, 0, 1]]);
    const [cell] = readsButNotNeeded(found, COPIED);
    expect(cell).toEqual({ row: 1, col: 4, accuracy: 0.95, share: 0 });
    expect(readsSentence(cell!, found, true, false)).toBe("After block 0, at letter 5 (position 4), the probe names the changed letter in 380 of 400 test pairs (0.950), yet copying that vector into the corrupted run restores 0.000 for this pair: copying it alone brings almost none of the answer back.");
    expect(readsSentence(cell!, found, true)).toContain("restores 0.000 on average:");
  });

  it("says why no probe is drawn, for each reason the server gives", () => {
    expect(probeAbsentSentence("not_copying")).toMatch(/This run was not trained on that text, so no probe is drawn\.$/);
    expect(probeAbsentSentence("tokeniser")).toMatch(/does not read each letter as one token, so no probe is drawn\.$/);
    expect(probeAbsentSentence("other_shape")).toContain("This pair is not of that shape (a newline, 8 different letters, the bar and the first 3 again, with the fourth letter changed to one not in the line)");
    expect(probeAbsentSentence(undefined)).toMatch(/This map was saved before the lab drew one\.$/);
    for (const reason of ["not_copying", "tokeniser", "other_shape", null] as const) {
      expect(probeAbsentSentence(reason)).not.toMatch(/uses|circuit|induction/);
    }
  });
});
