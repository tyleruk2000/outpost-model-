import { beforeEach, describe, expect, it, vi } from "vitest";
import { clearLesson, createLesson, changeLesson, readLesson, subscribeLesson, LESSON_TTL, selectLessonInput } from "./session";
import type { SavedObservation } from "../microscope/modelState";
import type { TargetData } from "../microscope/targets/targetsApi";

const source = { runId: "abcdefabcdef", step: 0, revision: "a".repeat(64), confirmPrivate: false };
const observed = { selection: source, manifest: { run_id: source.runId, step: 0, revision: source.revision,
  tokeniser: { sha256: "b".repeat(64) } }, raw: "{}" } as SavedObservation;
const targets = { source: { run_id: source.runId, step: 0, revision: source.revision },
  tokeniser: { sha256: "b".repeat(64) }, rows: [{ inputs: [1, 2], targets: [2, 3], pieces: [], ids: [1, 2, 3] }],
  dataset: { split_text_match: true } } as unknown as TargetData;
beforeEach(() => clearLesson());
describe("one example lifetime", () => {
  it("keeps the same exact input while changing stage and depth, without browser persistence", () => {
    const storage = vi.spyOn(Storage.prototype, "setItem");
    createLesson(observed, targets, 100);
    changeLesson({ stage: 9, depth: "technical", position: 1 }, 101);
    expect(readLesson(101)?.targets).toEqual(targets);
    expect(readLesson(101)?.stage).toBe(9);
    expect(readLesson(101)?.observation.selection).toEqual(source);
    expect(storage).not.toHaveBeenCalled();
  });
  it("expires at fifteen minutes rather than extending private lifetime on navigation", () => {
    createLesson(observed, targets, 100);
    changeLesson({ stage: 3 }, 100 + LESSON_TTL - 1);
    expect(readLesson(100 + LESSON_TTL - 1)).not.toBeNull();
    expect(readLesson(100 + LESSON_TTL)).toBeNull();
  });
  it("replaces all dependent evidence and notifies clear subscribers", () => {
    const notify = vi.fn(); const unsubscribe = subscribeLesson(notify);
    createLesson(observed, targets, 100);
    changeLesson({ stage: 12 }, 101);
    createLesson(observed, targets, 102);
    expect(readLesson(102)?.stage).toBe(0);
    clearLesson();
    expect(readLesson(103)).toBeNull(); expect(notify).toHaveBeenCalledTimes(4);
    unsubscribe();
  });
  it("refuses mismatched checkpoints, vocabularies, and changed training data", () => {
    expect(() => createLesson(observed, { ...targets, source: { ...targets.source, step: 2 } }, 0)).toThrow();
    expect(() => createLesson(observed, { ...targets, tokeniser: { ...targets.tokeniser, sha256: "c".repeat(64) } }, 0)).toThrow();
    expect(() => createLesson(observed, { ...targets, dataset: { ...targets.dataset!, split_text_match: false } }, 0)).toThrow();
    expect(readLesson(0)).toBeNull();
  });
});


it("retains an accepted recording separately when the input changes and replacement has not succeeded", () => {
  const value = createLesson(observed, targets);
  const capture = { checksum: "original", record: { probe: { position: 0, layer: 0, head: 0 } } } as unknown as import("../microscope/debugger/debuggerApi").CapturedStep;
  changeLesson({ capture });
  selectLessonInput({ position: 1 });
  expect(readLesson()?.capture).toBeUndefined();
  expect(readLesson()?.previousCapture).toBe(capture);
  changeLesson({ probeDraft: { name: "tok_emb.weight", row: 1, column: 0, rows: 1, columns: 1, position: 1, layer: 1, head: 1, batch_row: 0 } });
  expect(readLesson()?.previousCapture).toBe(capture);
  expect(readLesson()?.observation).toBe(value.observation);
});
