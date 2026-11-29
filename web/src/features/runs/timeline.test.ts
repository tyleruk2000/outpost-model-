import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../../api/client";
import type { TimelineSteps } from "../../api/types";
import { type Assembled, assemble, CHUNK, framesInOrder, listSteps, merge, nearestStep, newSteps, remaining, thin, type TimelineSource } from "./timelineHelpers";

interface Answer extends TimelineSteps {
  values: number[];
}

/** A server whose timeline covers `covered` (which a test may change between requests), answering each step with step × 10. */
function server(covered: () => number[], gone: number[] = []) {
  const asked: (number[] | null)[] = [];
  const source: TimelineSource<Answer, number, string> = {
    fetch: async (steps) => {
      asked.push(steps);
      const all = covered();
      const wanted = steps ?? all.slice(0, CHUNK);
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
  it("reads the first dozen, then the rest a dozen at a time, writing each step of progress", async () => {
    const { source, asked } = server(() => range(30));
    const written: number[] = [];
    const done = await assemble(source, null, (data) => written.push(Object.keys(data.frames).length), new AbortController().signal);
    expect(asked).toEqual([null, range(30).slice(12, 24), range(30).slice(24)]);
    expect(written).toEqual([12, 24, 30]);
    expect(done.complete).toBe(true);
    expect(framesInOrder(done).map((one) => one.frame)).toEqual(range(30).map((step) => step * 10));
  });

  it("keeps the first answer's steps while the run saves more, and says how many a newer list would change", async () => {
    let count = 14;
    const { source, asked } = server(() => range(count));
    const done = await assemble(source, null, () => (count = 16), new AbortController().signal);
    expect(asked).toEqual([null, [130, 140]]);
    expect(done.covered).toEqual(range(14));
    expect(done.latest).toEqual(range(16));
    expect(newSteps(done)).toBe(2);
    expect(done.complete).toBe(true);
  });

  it("finishes even when the thinned list moves on with every answer", async () => {
    // Past 60 saved steps each save moves most of the list: a new list on every request.
    let saved = 70;
    const { source, asked } = server(() => thin(range((saved += 1))));
    const done = await assemble(source, null, () => undefined, new AbortController().signal);
    expect(asked).toHaveLength(Math.ceil(60 / CHUNK));
    expect(done.complete).toBe(true);
    expect(Object.keys(done.frames)).toHaveLength(60);
    expect(framesInOrder(done)).toHaveLength(60);
  });

  it("takes on the newest list only when asked, reading the steps it lacks", async () => {
    let count = 14;
    const { source, asked } = server(() => range(count));
    const done = await assemble(source, null, () => undefined, new AbortController().signal);
    count = 16;
    asked.length = 0;
    const adopted = await assemble(source, { ...done, adopt: true }, () => undefined, new AbortController().signal);
    expect(asked).toEqual([[140], [150, 160]]);
    expect(adopted.covered).toEqual(range(16));
    expect(adopted.adopt).toBeUndefined();
    expect(adopted.complete).toBe(true);
  });

  it("takes on the newest list when the last step read has gone since", async () => {
    let count = 14;
    const gone: number[] = [];
    const { source, asked } = server(() => range(count), gone);
    const done = await assemble(source, null, () => undefined, new AbortController().signal);
    count = 16;
    gone.push(140);
    asked.length = 0;
    const adopted = await assemble(source, { ...done, adopt: true }, () => undefined, new AbortController().signal);
    expect(asked).toEqual([[140], null, [130, 150, 160].filter((step) => !(step in done.frames))]);
    expect(adopted.covered).toEqual(range(16));
    expect(adopted.complete).toBe(true);
  });

  it("carries on when the first request can open none of its steps, from the list the run gives", async () => {
    const { source, asked } = server(() => range(20), range(12));
    const done = await assemble(source, null, () => undefined, new AbortController().signal, range(20));
    expect(asked).toEqual([null, range(20).slice(12)]);
    expect(done.missing).toEqual(range(12));
    expect(done.meta).toBe("shared");
    expect(done.complete).toBe(true);
  });

  it("counts a step that could not be opened as missing, and a refused request's steps too", async () => {
    const { source } = server(() => range(26), [150, 250, 260]);
    const done = await assemble(source, null, () => undefined, new AbortController().signal);
    expect(done.missing).toEqual([150, 250, 260]);
    expect(done.notes).toEqual(["None of 250, 260 could be opened."]);
    expect(done.complete).toBe(true);
    expect(150 in done.frames).toBe(false);
  });

  it("carries on from what was read before, and with all read, reads nothing more unless asked", async () => {
    let count = 20;
    const { source, asked } = server(() => range(count));
    const part = merge<Answer, number, string>(null, await source.fetch(null, null, new AbortController().signal), {
      meta: "shared",
      frames: range(12).map((step) => [step, step * 10]),
    });
    asked.length = 0;
    const done = await assemble(source, part, () => undefined, new AbortController().signal);
    expect(asked).toEqual([range(20).slice(12)]);
    count = 22;
    asked.length = 0;
    const again = await assemble(source, done, () => undefined, new AbortController().signal);
    expect(asked).toEqual([]);
    expect(again.covered).toEqual(range(20));
    expect(newSteps(again)).toBe(0); // no answer has told it of the new steps yet
  });

  it("passes any other refusal on", async () => {
    const source: TimelineSource<Answer, number, string> = {
      fetch: vi.fn(async () => {
        throw new ApiError({ status: 400, code: "bad_layer", message: "There is no layer 9." });
      }),
      split: () => ({ meta: "", frames: [] }),
    };
    await expect(assemble(source, null, () => undefined, new AbortController().signal)).rejects.toThrow("There is no layer 9.");
  });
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
