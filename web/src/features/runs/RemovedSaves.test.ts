import { describe, expect, it } from "vitest";
import { removedCheckpointsFor, removedFor } from "./RemovedSaves";

const run = { id: "a".repeat(12), kind: "gpt", archived: false, checkpoints: [0, 40, 60], steps_available: [0, 40, 60] };
const saved = { checkpoints: [0, 20, 40, 60], snapshots: [10, 30, 50] };

describe("removed saves", () => {
  it("names every recorded save with no file for the timeline and the step slider", () => {
    expect(removedFor(run, saved)).toEqual([10, 20, 30, 50]);
  });

  it("names only checkpoints for the run page's checkpoint table: a deleted snapshot was never a checkpoint", () => {
    expect(removedCheckpointsFor(run, saved)).toEqual([20]);
  });

  it("does not call a checkpoint gone while a save at its step remains", () => {
    expect(removedCheckpointsFor({ ...run, steps_available: [0, 20, 40, 60] }, saved)).toEqual([]);
  });

  it("names none for an archived run or before the records load", () => {
    expect(removedCheckpointsFor({ ...run, archived: true }, saved)).toEqual([]);
    expect(removedCheckpointsFor(run, undefined)).toEqual([]);
  });
});
