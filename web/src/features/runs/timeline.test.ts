import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../../api/client";
import type { TimelineSteps } from "../../api/types";
import { type Assembled, assemble, CHUNK, framesInOrder, listSteps, nearestStep, newSteps, remaining, reselect, thin, type TimelineSource } from "./timelineHelpers";

interface Answer extends TimelineSteps {
  values: number[];
}

/** A server whose timeline covers `covered` (which a test may change between requests), answering each step with step × 10. */
function server(covered: () => number[], gone: number[] = []) {
  const asked: number[][] = [];
  const source: TimelineSource<Answer, number, string> = {
    fetch: async (steps) => {
      asked.push(steps);
      const all = covered();
      const wanted = steps;
      const answered = wanted.filter((step) => !gone.includes(step));
      if (answered.length === 0) throw new ApiError({ status: 404, code: "checkpoint_not_found", message: `None of ${wanted.join(", ")} could be opened.` });
      return { steps: answered, all_steps: all, missing: wanted.filter((step) => gone.includes(step)), unreadable: [], values: answered.map((step) => step * 10) };
    },
    split: (answer) => ({ meta: "shared", frames: answer.steps.map((step, k) => [step, answer.values[k] as number]) }),
  };
  return { source, asked };
}

const range = (count: number, every = 10) => Array.from({ length: count }, (_, index) => (index + 1) * every);

describe("assemble", () => {
  it("requests the pinned steps a dozen at a time, writing each step of progress", async () => {
    const covered = range(30);
    const { source, asked } = server(() => covered);
    const written: number[] = [];
    const done = await assemble(source, null, (data) => written.push(Object.keys(data.frames).length), new AbortController().signal, covered);
    expect(asked).toEqual([covered.slice(0, 12), covered.slice(12, 24), covered.slice(24)]);
    expect(written).toEqual([12, 24, 30]);
    expect(done.complete).toBe(true);
    expect(framesInOrder(done).map((one) => one.frame)).toEqual(covered.map((step) => step * 10));
  });

  it("keeps its shared selection while the run saves more, and records the changed list", async () => {
    let count = 14;
    const covered = range(count);
    const { source, asked } = server(() => range(count));
    const done = await assemble(source, null, () => (count = 16), new AbortController().signal, covered);
    expect(asked).toEqual([covered.slice(0, 12), [130, 140]]);
    expect(done.covered).toEqual(covered);
    expect(done.latest).toEqual(range(16));
    expect(newSteps(done)).toBe(2);
    expect(done.complete).toBe(true);
  });

  it("finishes even when the server's thinned list moves on with every answer", async () => {
    let saved = 70;
    const covered = thin(range(saved));
    const { source, asked } = server(() => thin(range((saved += 1))));
    const done = await assemble(source, null, () => undefined, new AbortController().signal, covered);
    expect(asked).toHaveLength(Math.ceil(60 / CHUNK));
    expect(asked.flat()).toEqual(covered);
    expect(done.complete).toBe(true);
    expect(framesInOrder(done)).toHaveLength(60);
  });

  it("keeps only frames in a new selection, rechecking earlier missing steps still listed", async () => {
    let listed = range(14);
    const gone = [120, 130];
    const { source, asked } = server(() => listed, gone);
    const done = await assemble(source, null, () => undefined, new AbortController().signal, listed);
    expect(done.missing).toEqual([120, 130]);
    listed = range(16).filter((step) => step !== 130);
    gone.length = 0;
    asked.length = 0;
    const adopted = await assemble(source, reselect(done, listed), () => undefined, new AbortController().signal, listed);
    expect(asked).toEqual([[120, 150, 160]]);
    expect(adopted.covered).toEqual(listed);
    expect(adopted.missing).toEqual([]);
    expect(adopted.notes).toEqual([]);
    expect(adopted.complete).toBe(true);
  });

  it("carries on when the first request can open none of its named steps", async () => {
    const covered = range(20);
    const { source, asked } = server(() => covered, range(12));
    const done = await assemble(source, null, () => undefined, new AbortController().signal, covered);
    expect(asked).toEqual([covered.slice(0, 12), covered.slice(12)]);
    expect(done.missing).toEqual(range(12));
    expect(done.meta).toBe("shared");
    expect(done.complete).toBe(true);
  });

  it("counts a step that could not be opened as missing, and a refused request's steps too", async () => {
    const covered = range(26);
    const { source } = server(() => covered, [150, 250, 260]);
    const done = await assemble(source, null, () => undefined, new AbortController().signal, covered);
    expect(done.missing).toEqual([150, 250, 260]);
    expect(done.notes).toEqual(["None of 250, 260 could be opened."]);
    expect(done.complete).toBe(true);
    expect(150 in done.frames).toBe(false);
  });

  it("continues after an interrupted read without asking for frames already cached", async () => {
    const covered = range(20);
    const { source, asked } = server(() => covered);
    const abort = new AbortController();
    const write = vi.fn((data: Assembled<number, string>) => {
      if (!data.complete) abort.abort();
    });
    await expect(assemble(source, null, write, abort.signal, covered)).rejects.toThrow();
    const part = write.mock.calls[0]?.[0] ?? null;
    asked.length = 0;
    const done = await assemble(source, part, () => undefined, new AbortController().signal, covered);
    expect(asked).toEqual([covered.slice(12)]);
    expect(done.complete).toBe(true);
  });

  it.each(["bad_layer", "timeline_reference_unavailable", "checkpoint_access_denied", "out_of_memory", "checkpoint_read_failed"])(
    "passes a %s refusal through without counting the steps as missing", async (code) => {
      const failure = new ApiError({ status: 400, code, message: "This request failed." });
      const source: TimelineSource<Answer, number, string> = {
        fetch: vi.fn(async () => { throw failure; }),
        split: () => ({ meta: "", frames: [] }),
      };
      const write = vi.fn();
      await expect(assemble(source, null, write, new AbortController().signal, range(20))).rejects.toBe(failure);
      expect(write).not.toHaveBeenCalled();
    },
  );
});

describe("helpers", () => {
  it("thins as the server does", () => {
    const steps = range(100);
    const thinned = thin(steps);
    expect(thinned).toHaveLength(60);
    expect(thinned.slice(0, 8)).toEqual([10, 30, 40, 60, 80, 90, 110, 130]);
    expect(thinned.at(-1)).toBe(1000);
    expect(thin([4, 8])).toEqual([4, 8]);
  });

  it("lists what is left to read", () => {
    const assembled: Pick<Assembled<number, string>, "covered" | "frames" | "missing"> = { covered: [1, 2, 3, 4], frames: { 1: 0 }, missing: [3] };
    expect(remaining(assembled)).toEqual([2, 4]);
  });

  it("names steps as a person reads them, and finds the nearest", () => {
    expect(listSteps([5])).toBe("step 5");
    expect(listSteps([5, 10, 15])).toBe("steps 5, 10 and 15");
    expect(nearestStep([10, 20, 40], 29)).toBe(1);
    expect(nearestStep([10, 20, 40], 15)).toBe(0);
    expect(nearestStep([], 15)).toBe(-1);
  });
});
