import { describe, expect, it } from "vitest";
import { LIMITS } from "../../components/processFlow/types";
import fixture from "./interventionsFixture.json";
import type { CheckReply, MapResult } from "./interventionsApi";
import { passBoxes, patchedRun, placeOf, threeRunsFlow } from "./threeRunsFlow";

const check = fixture.check as unknown as CheckReply;
const result = fixture.job_ready.result as unknown as MapResult;
const SOURCE = "The fixture's check and map";

describe("the boxes of the forward pass", () => {
  it("follows gpt.py's order for the saved architecture, with the microscope's ids", () => {
    expect(passBoxes(check.architecture).map(box => box.id)).toEqual([
      "input", "embedding", "block-0-attention", "block-0-add-attn", "block-0-feed-forward", "block-0-add-mlp",
      "block-1-attention", "block-1-add-attn", "block-1-feed-forward", "block-1-add-mlp", "final-norm", "output"]);
  });

  it("draws no MLP for a model without one, a replacement without residual connections, and no final norm without layer norm", () => {
    const boxes = passBoxes({ ...check.architecture, use_mlp: false, use_residual: false, use_layer_norm: false, n_layer: 1 });
    expect(boxes.map(box => box.label)).toEqual(["Tokens", "Embeddings, token and position", "Block 0 attention", "Block 0 replace", "Scores"]);
  });

  it("stays within the component's 40 boxes a lane for Medium, six blocks", () => {
    expect(passBoxes({ ...check.architecture, n_layer: 6 }).length).toBeLessThanOrEqual(LIMITS.nodes);
  });
});

describe("the three lanes", () => {
  it("ends each lane's source with a full stop, so the plan's words that follow it read as their own sentence", () => {
    const flow = threeRunsFlow(check, null, SOURCE)!;
    expect(flow.lanes.map(lane => lane.record.source)).toEqual([`${SOURCE}.`, `${SOURCE}.`, `${SOURCE}.`]);
    expect(threeRunsFlow(check, null, `${SOURCE}.`)!.lanes[0]!.record.source).toBe(`${SOURCE}.`);
  });

  it("before a map: the clean and corrupted runs as recorded, the patched one as the plan", () => {
    const flow = threeRunsFlow(check, null, SOURCE)!;
    expect(flow.lanes.map(lane => [lane.title, lane.record.mode])).toEqual([["Clean", "recorded"], ["Corrupted", "recorded"], ["Corrupted with one patch", "plan"]]);
    expect(flow.across).toEqual([]);
    const scores = flow.lanes[0]!.record.nodes.at(-1)!.figures!;
    expect(scores[0]).toMatchObject({ value: check.margins!.clean, unit: "score", basis: "measured" });
    expect(scores[1]).toMatchObject({ text: "“b”" });
    expect(flow.lanes[2]!.record.nodes.every(node => node.state === "not_started")).toBe(true);
    expect(flow.summary).toBe("Clean run: margin +9.822, top token “b”. Corrupted run: margin −9.268, top token “a”. "
      + "Corrupted run with one patch: not run yet. Patch every place, then choose a cell of a map.");
  });

  it("is not drawn for a refused pair", () => {
    expect(threeRunsFlow(fixture.check_refused as unknown as CheckReply, null, SOURCE)).toBeNull();
  });

  it("marks the chosen residual cell on the clean and patched lanes, with the arrow between them and the patched run's own figures", () => {
    const site = { map: "resid" as const, row: 1, col: 7 };
    const flow = threeRunsFlow(result, { result, site }, SOURCE)!;
    const box = "block-0-add-mlp";
    expect(flow.lanes[0]!.record.nodes.find(node => node.id === box)!.highlight).toBe("copied from here");
    const patched = flow.lanes[2]!.record.nodes;
    const at = patched.findIndex(node => node.id === box);
    expect(patched[at]).toMatchObject({ highlight: "replaced here", tags: ["position 7"] });
    expect(patched.slice(0, at).every(node => node.tags?.[0] === "same as corrupted")).toBe(true);
    expect(patched.slice(at + 1).every(node => node.tags?.[0] === "recomputed")).toBe(true);
    expect(flow.across).toEqual([{ fromLane: 0, from: box, toLane: 2, to: box, label: "one vector of 32 numbers, the residual stream after block 0, position 7 (“c”)" }]);
    const output = patched.at(-1)!;
    expect(output.figures![0]!.value).toBe(result.maps.resid.margins[1]![7]);
    expect(output.figures![1]).toMatchObject({ label: "restored share", text: "1.000", basis: "worked_out" });
    expect(output.marks).toEqual(["top token is the clean answer"]);
    expect(flow.summary).toContain("Patched at the residual stream after block 0, position 7 (“c”): margin +9.822, restored share 1.000, its top token is the clean answer.");
  });

  it("puts a head's patch on its block's attention box, at every position for the heads map", () => {
    const flow = threeRunsFlow(result, { result, site: { map: "heads", row: 1, col: 0 } }, SOURCE)!;
    expect(flow.lanes[2]!.record.nodes.find(node => node.id === "block-1-attention")).toMatchObject({ tags: ["head 0", "every position"] });
    expect(flow.across[0]!.label).toBe("16 numbers at each of 8 positions, head 0 of block 1");
    expect(patchedRun({ map: "heads", row: 1, col: 0 }, result)!.restored).toBe(result.maps.heads.restored[1]![0]);
  });

  it("says the three runs are the same at a position before the first change, for a causal model", () => {
    const flow = threeRunsFlow(result, { result, site: { map: "outputs", row: 0, col: 2 } }, SOURCE)!;
    expect(flow.summary).toContain("Position 2 comes before the first changed position, and the model reads only earlier tokens, so at this position the three runs are the same.");
    const open = { ...result, architecture: { ...result.architecture, use_causal_mask: false } };
    expect(threeRunsFlow(open, { result: open, site: { map: "outputs", row: 0, col: 2 } }, SOURCE)!.summary).not.toContain("the three runs are the same");
  });

  it("refuses a cell that is not on the map", () => {
    expect(placeOf({ map: "resid", row: 9, col: 0 }, result)).toBeNull();
    expect(placeOf({ map: "head_by_position", row: 99, col: 0 }, result)).toBeNull();
    expect(threeRunsFlow(result, { result, site: { map: "heads", row: 0, col: 5 } }, SOURCE)!.lanes[2]!.record.mode).toBe("plan");
  });
});
