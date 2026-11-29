import { describe, expect, it } from "vitest";
import { estimateTrainingSeconds, formatDuration } from "./estimateHelpers";

const tiny = { n_layer: 2, n_head: 2, n_embd: 64, block_size: 64 };
const medium = { n_layer: 6, n_head: 6, n_embd: 288, block_size: 256 };

describe("estimateTrainingSeconds", () => {
  const run = { ...tiny, batch_size: 32, steps: 500, eval_interval: 50 };
  // `GPT(...).parameter_count()` for each shape with a vocabulary of 96.
  const TINY = 110_336;
  const MEDIUM = 6_096_384;

  it("grows with the number of steps", () => {
    expect(estimateTrainingSeconds({ ...run, steps: 1000 }, TINY, "cpu")).toBeGreaterThan(estimateTrainingSeconds(run, TINY, "cpu"));
  });

  it("puts the tiny preset's default run at well under two minutes on a CPU", () => {
    const seconds = estimateTrainingSeconds(run, TINY, "cpu");
    expect(seconds).toBeGreaterThan(5);
    expect(seconds).toBeLessThan(120);
  });

  it("puts a medium run far above a tiny one", () => {
    const tinySeconds = estimateTrainingSeconds(run, TINY, "cpu");
    const mediumSeconds = estimateTrainingSeconds({ ...run, ...medium }, MEDIUM, "cpu");
    expect(mediumSeconds).toBeGreaterThan(20 * tinySeconds);
  });

  it("expects a graphics processor to be faster for a big model", () => {
    const big = { ...run, ...medium };
    expect(estimateTrainingSeconds(big, MEDIUM, "cuda")).toBeLessThan(estimateTrainingSeconds(big, MEDIUM, "cpu"));
  });
});

describe("formatDuration", () => {
  it.each([
    [4, "under 10 seconds"],
    [42, "about 40 seconds"],
    [75, "about 1 minute"],
    [190, "about 3 minutes"],
    [3 * 3600 + 600, "about 3 hours"],
  ])("writes %i seconds as %s", (seconds, text) => {
    expect(formatDuration(seconds)).toBe(text);
  });
});
