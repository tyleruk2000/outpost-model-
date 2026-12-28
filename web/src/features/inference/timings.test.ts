import { describe, expect, it } from "vitest";
import fixture from "./inferenceFixture.json";
import type { ChangedResult, FirstSecondResult, InferenceRecord, ReplyResult } from "./inferenceApi";
import { compareWords, gap, keptOnly, loadNowWords, loadWords, median, ms, NO_MEASURABLE_DIFFERENCE, overlapVerdict, sameWords, spread, spreadWords, stepTimes, whereWords } from "./timings";
import { layerWords, positionsWords } from "./ChangedPrompt";
import { fitWords } from "./FirstSecond";

describe("the straight line through the uncached first step, in words", () => {
  it("gives the fixed cost and the cost per position only when both are positive", () => {
    expect(fitWords({ fixed: 0.5, per_position: 0.01 })).toMatch(/gives 0\.5 ms a step whatever its length .* and 0\.01 ms for each more position\.$/);
    expect(fitWords({ fixed: 0.761, per_position: -0.006 })).toMatch(/does not rise with the prompt length on this run .* no cost per position can be read/);
    expect(fitWords({ fixed: -0.1, per_position: 0.02 })).toMatch(/gives 0\.02 ms for each more position; its value at no positions, -0\.1 ms, is not a time/);
  });
});

// Made by the server's own code on a tiny GPT trained in the tests: none of its numbers is about a real model.
expect(fixture.real_model).toBe(false);
const two = fixture.records["2"] as unknown as InferenceRecord<FirstSecondResult>;
const three = fixture.records["3"] as unknown as InferenceRecord<ReplyResult>;
const five = fixture.records["5"] as unknown as InferenceRecord<ChangedResult>;

describe("the page's arithmetic is the server's", () => {
  it("gives section 2's medians and ranges per length from the kept rows, as cache_lab.summarise_first_and_second does", () => {
    const kept = keptOnly(two.result.rows);
    for (const entry of two.result.summary.by_length) {
      const times = (cache: boolean, step: number) => kept.filter(row => row.length === entry.length && row.cache === cache).map(row => row.forward_ms[step]!);
      expect(spread(times(true, 0))).toEqual(entry.first_cached);
      expect(spread(times(false, 1))).toEqual(entry.second_uncached);
      expect(overlapVerdict(times(true, 1), times(false, 1))).toEqual(entry.second_step);
    }
  });

  it("gives section 5's spreads and verdict as the server's summary does", () => {
    const times = (way: string) => five.result.repetitions.filter(rep => rep.way === way && !rep.warmup).map(rep => rep.forward_ms);
    expect(spread(times("rebuild"))).toEqual(five.result.summary.rebuild);
    expect(overlapVerdict(times("reuse"), times("rebuild"))).toEqual(five.result.summary.comparison);
  });

  it("takes medians of even and odd counts, and calls touching ranges overlapping, as cache_lab does", () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(overlapVerdict([1, 2], [2, 3])).toEqual({ overlap: true, ratio: null, words: NO_MEASURABLE_DIFFERENCE });
    expect(overlapVerdict([1, 2], [3, 5])).toEqual({ overlap: false, ratio: 4 / 1.5, words: null });
  });

  it("leaves the warm-up out of each step's times", () => {
    const times = stepTimes(three.result.repetitions, true);
    const kept = three.result.repetitions.filter(rep => rep.cache && !rep.warmup);
    expect(times.length).toBe(three.result.settings.max_new_tokens);
    expect(times[0]).toEqual(kept.map(rep => rep.steps[0]!.forward_ms));
  });
});

describe("the words", () => {
  it("never compares fewer than 3 kept repetitions, and words a comparison by the rule otherwise", () => {
    const one = { median: 1, min: 1, max: 1, count: 1 };
    expect(compareWords(one, { ...one, median: 2, min: 2, max: 2 }, { overlap: false, ratio: 2, words: null }, { slowerName: "it", fasterName: "that" }))
      .toBe("not compared: one kept repetition each way, fewer than the 3 the page needs to read a range");
    const a = { median: 1, min: 0.9, max: 1.1, count: 5 }, b = { median: 2, min: 1.8, max: 2.4, count: 5 };
    expect(compareWords(a, b, { overlap: false, ratio: 2, words: null }, { slowerName: "without the cache it", fasterName: "with it" }))
      .toBe("on this run without the cache it took 2 times as long as with it; the ranges do not overlap");
    expect(compareWords(a, { ...b, min: 1 }, { overlap: true, ratio: null, words: NO_MEASURABLE_DIFFERENCE }, { slowerName: "x", fasterName: "y" }))
      .toBe("no difference this machine could measure: the two ranges overlap");
  });

  it("prints times, spreads and gaps one way", () => {
    expect(ms(0.304166)).toBe("0.304 ms");
    expect(ms(12.345)).toBe("12.3 ms");
    expect(spreadWords({ median: 0.3, min: 0.29, max: 0.35, count: 5 })).toBe("median 0.3 ms (0.29 to 0.35 ms)");
    expect(gap(0)).toBe("exactly 0");
    expect(gap(9.5367431640625e-7)).toBe("9.5 × 10⁻⁷");
    expect(gap(0.4811898)).toBe("0.4812");
  });

  it("says the load against the hardware threads, and what a busy machine means", () => {
    expect(loadWords({ load_before: [5, 1, 1], load_after: [6, 1, 1], cpu_count: 12 })).toBe("The 1-minute load average was 5 before and 6 after, against 12 hardware threads.");
    expect(loadWords({ load_before: [56.33, 61, 61], load_after: [11, 60, 61], cpu_count: 12 })).toBe("The 1-minute load average was 56.33 before and 11 after, against 12 hardware threads. "
      + "That is above one per hardware thread: other processes were waiting for the processor during the measurement, so a difference smaller than the ranges cannot be read as real.");
    expect(loadWords({ load_before: null, load_after: null, cpu_count: 12 })).toContain("does not report its load");
    expect(loadNowWords([13, 1, 1], 12)).toContain("a measurement now will be noisy");
    expect(loadNowWords([1, 1, 1], 12)).not.toContain("noisy");
  });

  it("names the device, threads and repetitions, with the warm-up left out", () => {
    expect(whereWords(three)).toBe(`Measured on the CPU at 1 thread, PyTorch ${three.conditions.torch}. 1 kept repetition of each way, after one warm-up of each way that is kept in the record and left out of every median and range.`);
  });

  it("gives the gap beside the largest score and whether the tokens agreed, never calling them identical", () => {
    const words = sameWords(three.result.same, { a: "the cached", b: "the uncached run" });
    expect(words).toContain(`was ${gap(three.result.same.worst_gap.gap)}, at step ${three.result.same.worst_gap.step}`);
    expect(words.toLowerCase()).not.toContain("identical");
    expect(sameWords({ ...three.result.same, tokens_equal: false, parted_at: 4 }, { a: "a", b: "b" })).toMatch(/^They drew different tokens first at step 4\./);
  });

  it("reads each layer's changed positions off the record's grid", () => {
    const { keys } = five.result.difference;
    expect(layerWords(keys[0]!, 0, 6)).toBe("Layer 0: only position 6 changed (largest 0.4812); before position 6 the largest difference was exactly 0.");
    expect(layerWords(keys[1]!, 1, 6)).toMatch(/^Layer 1: every position from 6 on changed \(largest 0\.6626\); before position 6 the largest difference was exactly 0\.$/);
    expect(positionsWords([0, 1, 1, 0, 1])).toBe("1 to 2 and 4");
  });
});
