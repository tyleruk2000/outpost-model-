import { describe, expect, it } from "vitest";
import fixture from "./interventionsFixture.json";
import type { MapResult, PatchTable, ReverseCell } from "./interventionsApi";
import {
  belowZero, beyondDomain, differsSentence, headByPositionTable, headRows, mattersCells, movedSentence, neededSentence,
  nothingLocalisedSentence, positionName, signed, three,
} from "./sentences";

const result = fixture.job_ready.result as unknown as MapResult;

const table = (restored: number[][], columns = ["t", "i", "x", "l", "z"]): PatchTable => ({
  kind: "resid", rows: ["after embeddings", ...restored.slice(1).map((_, i) => `after block ${i}`)], columns, restored,
  margins: restored.map(row => row.map(() => 0)), flips: restored.map(row => row.map(() => false)),
});

describe("numbers", () => {
  it("prints three decimals as measured, never rounding 1.001 to 1, with a real minus sign", () => {
    expect(three(1.0012)).toBe("1.001");
    expect(three(-0.0124)).toBe("−0.012");
    expect(three(-0.0001)).toBe("0.000");
    expect(signed(9.8221)).toBe("+9.822");
    expect(signed(-9.2677)).toBe("−9.268");
  });

  it("marks a cell beyond −1 to 1 only when its printed value is, so a mark agrees with the number", () => {
    const found = beyondDomain([[1.0004, 1.0006, -1.2], [0.5, -0.0004, -0.3]]);
    expect(found.above).toEqual([{ row: 0, col: 1, value: 1.0006 }]);
    expect(found.below).toEqual([{ row: 0, col: 2, value: -1.2 }]);
    expect(belowZero([[1.0004, 1.0006, -1.2], [0.5, -0.0004, -0.3]]).map(cell => [cell.row, cell.col])).toEqual([[0, 2], [1, 2]]);
  });

  it("marks exactly the cells whose printed number is beyond 1 or below 0, at the rounding ties too", () => {
    // 1.0005 prints 1.000 (it is 1.000499… as a float) and −0.0005 prints −0.001.
    const values = [[1.0005, -0.0005, -1.0005, 2.0005]];
    expect(values[0]!.map(three)).toEqual(["1.000", "−0.001", "−1.000", "2.001"]);
    expect(beyondDomain(values).above.map(cell => cell.col)).toEqual([3]);
    expect(beyondDomain(values).below).toEqual([]);
    expect(belowZero(values).map(cell => cell.col)).toEqual([1, 2]);
  });

  it("names a position with its token piece", () => {
    expect(positionName(3, ["t", "i", "x", "l"])).toBe("position 3 (“l”)");
    expect(positionName(9, ["t"])).toBe("position 9");
  });
});

describe("the residual map's moved sentence", () => {
  it("says where copying works when one row restores at one position and the next at another", () => {
    const resid = table([[0, 0, 0, 1, 0], [0, 0, 0, 0.0004, 1.001], [0, 0, 0, 0, 1]]);
    expect(movedSentence(resid)).toBe(
      "After embeddings, copying the residual stream restores 0.5 or more only at position 3 (“l”) (1.000). "
      + "After block 0, only at position 4 (“z”) (1.001), and at position 3 (“l”) it restores 0.000. "
      + "So inside block 0, the position where copying brings the answer back moved from 3 to 4.");
  });

  it("is not shown when the place does not move, or when a row restores at two positions", () => {
    expect(movedSentence(table([[0, 0, 0, 0, 1], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]))).toBeNull();
    expect(movedSentence(table([[0, 0, 0.6, 1, 0], [0, 0, 0, 0, 1]]))).toBeNull();
    // The fixture's pair changes its last token, so nothing moves.
    expect(movedSentence(result.maps.resid)).toBeNull();
  });
});

describe("cells that matter, and nothing localised", () => {
  it("names a cell the map found before the two every causal map restores by construction", () => {
    const resid = table([[0, 0, 0, 1, 0], [0, 0, 0, 0.7, 0.9], [0, 0, 0, 0, 1]]);
    expect(mattersCells(resid, [3]).map(cell => [cell.row, cell.col])).toEqual([[1, 4], [1, 3]]);
  });

  it("says nothing is localised only when every cell is under 0.2 in size", () => {
    const name = ({ row, col }: { row: number; col: number }) => `block ${row}, head ${col}`;
    expect(nothingLocalisedSentence([[0.1, -0.19]], name, "head")).toBe(
      "No single head restores 0.2 or more of the margin for this pair: the largest in size is −0.190, at block 0, head 1.");
    expect(nothingLocalisedSentence([[0.1, -0.2]], name, "head")).toBeNull();
    expect(nothingLocalisedSentence([], name, "head")).toBeNull();
  });
});

describe("differs but does not matter", () => {
  const cell = (fields: Partial<ReverseCell>): ReverseCell => ({ layer: 1, position: 3, margin: 8.9, moved: 0.001, restored: 0.0002, both_under: true, ...fields });
  const rows = ["after embeddings", "after block 0", "after block 1"];
  const pieces = ["t", "i", "x", "l", "z"];

  it("says the answer does not depend on the vector only when both directions are under 0.05", () => {
    expect(differsSentence(cell({}), 0.069, rows, pieces, [3], true)).toBe(
      "After block 0, at position 3 (“l”), the two runs differ by 0.069, but copying that vector into the corrupted run restores 0.000 of the answer, "
      + "and copying the corrupted vector into the clean run moves its margin by 0.001 of the gap. For this pair, the answer does not depend on that vector. "
      + "This is a changed position: the token’s own embedding is still in the stream here, carried by the residual connection.");
  });

  it("otherwise says only that copying it alone brings almost none of the answer back", () => {
    const text = differsSentence(cell({ moved: -0.31, both_under: false, position: 4 }), 0.164, rows, pieces, [3], true);
    expect(text).toContain("copying it alone brings almost none of the answer back");
    expect(text).toContain("moves its margin by −0.310 of the gap, so this check cannot say the answer does not depend on it.");
    expect(text).not.toContain("does not depend on that vector");
    expect(text).not.toContain("changed position");
  });
});

describe("switching off against patching", () => {
  const rows = headRows(result);

  it("takes every head's patch, ablations and output difference from the result", () => {
    expect(rows).toHaveLength(result.ablations.length);
    const first = rows[0]!;
    expect(first.restored).toBe(result.maps.heads.restored[0]![0]);
    expect(first.change).toBeCloseTo(result.ablations[0]!.mean - result.margins!.clean, 12);
    expect(first.difference).toBe(result.readings.head_difference[0]![0]);
  });

  it("builds the needed sentence in the form its measured output difference chooses", () => {
    const base = { layer: 1, head: 0, restored: -0.006, zero: 1, mean: 2.852, change: 2.852 - 8.923, difference: 0.03 };
    // The design's worked example: 8.92 falls to 2.85 (probe 2).
    expect(neededSentence(base, 8.923)).toBe(
      "Switching off block 1, head 0 on the clean prompt (mean ablation) lowers the margin from +8.923 to +2.852, taking away at least half of it, so the answer needs it. "
      + "Its output differs by only 0.030 between the two prompts, so copying it from the clean run restores −0.006. "
      + "Ablation asks whether a part is needed at all; patching asks whether it carries what differs between the two prompts.");
    expect(neededSentence({ ...base, difference: 0.41 }, 8.923)).toContain(
      "Its output differs by 0.410 between the two prompts, yet copying it from the clean run restores −0.006: that difference does not move the margin.");
  });

  it("is not shown for a head that is not needed, or one that carries some of the difference", () => {
    const base = { layer: 1, head: 0, restored: -0.006, zero: 1, mean: 2.852, change: 0, difference: 0.03 };
    // Probe 5's layer 1 head 1: 7.765 falls to 5.113, a third of the margin.
    expect(neededSentence({ ...base, mean: 5.113 }, 7.765)).toBeNull();
    expect(neededSentence({ ...base, mean: -2 }, -1)).toBeNull();
    expect(neededSentence({ ...base, restored: 0.05 }, 8.923)).toBeNull();
    // On the fixture's tiny run no head's ablation takes away half the clean margin.
    expect(rows.map(row => neededSentence(row, result.margins!.clean))).toEqual(rows.map(() => null));
  });
});

it("lays out the one-head-by-position rows as one map", () => {
  const map = headByPositionTable(result.maps.head_by_position, result.maps.resid.columns);
  expect(map.rows).toEqual(["block 0, head 0", "block 0, head 1", "block 1, head 0", "block 1, head 1"]);
  expect(map.restored[2]).toEqual(result.maps.head_by_position[2]!.restored);
});
