import { describe, expect, it } from "vitest";
import fixture from "./inferenceFixture.json";
import { batchCompareWords } from "./Batching";
import type { BatchingResult, BatchSize } from "./inferenceApi";

const entry = (fixture.records["6"].result as unknown as BatchingResult).summary.by_batch_size.find(row => row.batch_size === 2)!;
const spread = (median: number) => ({ median, min: median * 0.9, max: median * 1.1, count: 3 });
const timed = (batch: number, together: number, alone: number, ratio: number | null): BatchSize => ({
  ...entry, batch_size: batch,
  together: { ...entry.together, total_ms: spread(together) }, alone: { ...entry.alone, total_ms: spread(alone) },
  comparison: ratio === null ? { overlap: true, ratio: null, words: "no difference this machine could measure" } : { overlap: false, ratio, words: null },
});

describe("section 6's comparison in words (review of phase 6)", () => {
  it("names first the way that took longer, with a ratio above 1", () => {
    expect(batchCompareWords(timed(4, 10, 30, 3))).toBe("on this run writing the replies one after another took 3 times as long as writing them together; the ranges do not overlap");
    // The server's ratio is alone over together; below 1 the batch took longer, said that way round.
    expect(batchCompareWords(timed(4, 40, 10, 0.25))).toBe("on this run writing them together took 4 times as long as writing them one after another; the ranges do not overlap");
  });

  it("compares a batch of 1 too, since its two ways run different code", () => {
    const words = batchCompareWords(timed(1, 40, 10, 0.25));
    expect(words).toMatch(/^one prompt, so nothing is batched or padded, but the two ways run different code/);
    expect(words).toContain("writing them together took 4 times as long");
    expect(batchCompareWords(timed(1, 10, 10, null))).toContain("no difference this machine could measure");
  });
});
