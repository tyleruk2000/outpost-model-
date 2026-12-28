import { describe, expect, it } from "vitest";
import fixture from "./interventionsFixture.json";
import type { MapResult } from "./interventionsApi";
import { patchRequest } from "./reproducePatch";

const result = fixture.job_ready.result as unknown as MapResult;
const corrupted = result.prompts.corrupted!.ids;
const last = corrupted.length - 1;

describe("the patch snippet's request for the chosen cell", () => {
  it("asks for the residual stream at one layer and position", () => {
    const request = patchRequest(result, { map: "resid", row: 1, col: last })!;
    expect(request).toMatchObject({ run_id: result.source.run_id, step: result.source.step, ids: result.prompts.clean.ids, layer: 1 });
    expect(request.patch).toEqual({ corrupted_ids: corrupted, answers: result.answers!.ids, kind: "resid", positions: [last] });
  });

  it("reads the block and part from an output row's label", () => {
    const rows = result.maps.outputs.rows;
    const mlp = rows.findIndex(row => row.startsWith("MLP"));
    const request = patchRequest(result, { map: "outputs", row: mlp, col: 0 })!;
    expect(request.patch!.kind).toBe("mlp");
    expect(request.layer).toBe(Number(/block (\d+)/.exec(rows[mlp]!)![1]));
  });

  it("copies a head at every position for the heads map, and at one for its by-position row", () => {
    const head = patchRequest(result, { map: "heads", row: 0, col: 1 })!;
    expect([head.layer, head.head, head.patch!.positions]).toEqual([0, 1, corrupted.map((_, i) => i)]);
    const row = result.maps.head_by_position[0]!;
    const one = patchRequest(result, { map: "head_by_position", row: 0, col: 2 })!;
    expect([one.layer, one.head, one.patch!.positions]).toEqual([row.layer, row.head, [2]]);
  });

  it("has nothing to ask for a cell the map does not have", () => {
    expect(patchRequest(result, { map: "resid", row: 99, col: 0 })).toBeNull();
    expect(patchRequest(result, { map: "head_by_position", row: 99, col: 0 })).toBeNull();
  });
});
