import assert from "node:assert/strict";
import test from "node:test";
import { coordinateComparison, splitIds, weightedUnit } from "./worker-diagnostic.mjs";

test("the diagnostic inserts markers around each consecutive content stretch", () => {
  const ids = [101, ...Array(255).fill(123), 102];
  const parts = splitIds(ids);
  assert.deepEqual(parts.map(part => [part.weight, part.ids.length, part.ids[0], part.ids.at(-1)]), [[254, 256, 101, 102], [1, 3, 101, 102]]);
  assert.deepEqual(splitIds([101, 102]), [{ weight: 0, ids: [101, 102] }]);
});

test("weighted unit vectors use Float32 writes and report cosine drift separately", () => {
  const [, combined] = weightedUnit([Float32Array.from([1, 0]), Float32Array.from([0, 1])], [2, 1]);
  assert.equal(combined[0], Math.fround(2 / Math.sqrt(5)));
  assert.equal(combined[1], Math.fround(1 / Math.sqrt(5)));
  const difference = coordinateComparison([1, 0], [0.8, 0.6]);
  assert.equal(difference.max_abs, 0.6);
  assert.ok(Math.abs(difference.cosine - 0.8) < 1e-12);
});
