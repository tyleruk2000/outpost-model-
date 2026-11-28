import { describe, expect, it } from "vitest";
import { estimateTrainingSeconds, formatDuration, parameterCount } from "./estimate";

const tiny = { n_layer: 2, n_head: 2, n_embd: 64, block_size: 64 };
const small = { n_layer: 4, n_head: 4, n_embd: 128, block_size: 128 };
const medium = { n_layer: 6, n_head: 6, n_embd: 288, block_size: 256 };

describe("parameterCount", () => {
  // Each value is `GPT(...).parameter_count()` from the server for the same shape.
  it.each([
    ["tiny", tiny, 96, 110_336],
    ["tiny", tiny, 1024, 169_728],
    ["tiny", tiny, 65, 108_352],
    ["small", small, 96, 822_016],
    ["small", small, 1024, 940_800],
    ["medium", medium, 96, 6_096_384],
    ["medium", medium, 1024, 6_363_648],
  ])("matches the server for %s at vocabulary %i", (_name, shape, vocab, expected) => {
    expect(parameterCount({ ...shape, vocab_size: vocab })).toBe(expected);
  });
});

describe("estimateTrainingSeconds", () => {
  const run = { ...tiny, vocab_size: 96, batch_size: 32, steps: 500, eval_interval: 50 };

  it("grows with the number of steps", () => {
    expect(estimateTrainingSeconds({ ...run, steps: 1000 }, "cpu")).toBeGreaterThan(estimateTrainingSeconds(run, "cpu"));
  });

  it("puts the tiny preset's default run at well under two minutes on a CPU", () => {
    const seconds = estimateTrainingSeconds(run, "cpu");
    expect(seconds).toBeGreaterThan(5);
    expect(seconds).toBeLessThan(120);
  });

  it("puts a medium run far above a tiny one", () => {
    const tinySeconds = estimateTrainingSeconds(run, "cpu");
    const mediumSeconds = estimateTrainingSeconds({ ...run, ...medium }, "cpu");
    expect(mediumSeconds).toBeGreaterThan(20 * tinySeconds);
  });

  it("expects a graphics processor to be faster for a big model", () => {
    const big = { ...run, ...medium };
    expect(estimateTrainingSeconds(big, "cuda")).toBeLessThan(estimateTrainingSeconds(big, "cpu"));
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
