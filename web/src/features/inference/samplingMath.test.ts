import { describe, expect, it } from "vitest";
import fixture from "./inferenceFixture.json";
import type { SeedsResult } from "./inferenceApi";
import {
  distribution, firstDifference, distinctReplies, distinct2, likeliestFirst, meanSurpriseBits, percent, probability, repeated4gramShare,
  stages, topKKeep, topKTie, topPKeep, nats,
} from "./samplingMath";
import { median } from "./timings";

// The reference values are the server's own (`sampling_lab.distribution` and `apply` in
// float64, from the fixture's float32 logits), written by server/tests/test_inference_fixture.py.
expect(fixture.real_model).toBe(false);
const { logits } = fixture.distribution;
const reference = fixture.sampling_reference;

const cases = [
  ...reference.columns.map(column => ({ name: `the distribution at ${column.temperature}, ${column.top_k ?? "off"}, ${column.top_p}`, logits, column })),
  ...reference.ties.settings.map(column => ({ name: `the tied row at ${column.temperature}, ${column.top_k ?? "off"}, ${column.top_p}`, logits: reference.ties.logits, column })),
];

describe("samplingMath against the server's numbers", () => {
  it.each(cases)("cuts the same tokens, in the same order, for $name", ({ logits: row, column }) => {
    const mine = distribution(row, column);
    expect(mine.kept).toEqual(column.kept);
    expect(mine.tokensLeft).toBe(column.tokens_left);
  });

  it.each(cases)("gives every probability within 1e-12 of the server's, and prints each the same, for $name", ({ logits: row, column }) => {
    const mine = distribution(row, column);
    column.probabilities.forEach((expected, id) => {
      expect(Math.abs(mine.probabilities[id]! - expected)).toBeLessThan(1e-12);
      expect(probability(mine.probabilities[id]!)).toBe(probability(expected));
    });
    expect(Math.abs(mine.topProbability - column.top_probability)).toBeLessThan(1e-12);
    expect(Math.abs(mine.entropy - column.entropy)).toBeLessThan(1e-12);
    expect(Math.abs(mine.massCut - column.mass_cut)).toBeLessThan(1e-12);
    // The page prints these four; the browser's and the server's print the same digits.
    expect(probability(mine.topProbability)).toBe(probability(column.top_probability));
    expect(nats(mine.entropy)).toBe(nats(column.entropy));
    expect(percent(mine.massCut)).toBe(percent(column.mass_cut));
  });

  it("marks the cuts on the running total where the server's kept set ends", () => {
    for (const { logits: row, column } of cases) {
      const steps = stages(row, column);
      // The top-p mark is the count the server kept; the top-k mark is k (or none).
      expect(steps.topP.kept).toBe(column.temperature < 1e-4 ? 1 : column.tokens_left);
      if (column.top_k !== null && column.top_k < row.length) expect(steps.topK.kept).toBe(column.top_k);
    }
  });

  // Seeded random rows under random settings, made by the server (review of phase 6): greedy
  // and near-greedy, top-k from 1 to past the vocabulary, top-p from 1e-9 to 1, equal scores.
  it.each(reference.random.map((row, index) => ({ index, ...row })))("matches the server on random row $index (temperature $temperature, top-k $top_k, top-p $top_p)", row => {
    const mine = distribution(row.logits, row);
    expect(mine.kept).toEqual(row.kept);
    expect(mine.tokensLeft).toBe(row.tokens_left);
    row.probabilities.forEach((expected, id) => {
      expect(Math.abs(mine.probabilities[id]! - expected)).toBeLessThan(1e-12);
      expect(probability(mine.probabilities[id]!)).toBe(probability(expected));
    });
    expect(probability(mine.topProbability)).toBe(probability(row.top_probability));
    expect(nats(mine.entropy)).toBe(nats(row.entropy));
    expect(percent(mine.massCut)).toBe(percent(row.mass_cut));
  });

  it("covers the edges the random rows are meant to reach", () => {
    const rows = reference.random;
    expect(rows.some(row => row.temperature === 0)).toBe(true);
    expect(rows.some(row => row.top_k !== null && row.top_k > row.logits.length)).toBe(true);
    expect(rows.some(row => row.top_p === 1e-9)).toBe(true);
    expect(rows.some(row => row.top_p < 1 && new Set(row.logits).size < row.logits.length && row.tokens_left > 1)).toBe(true);
  });

  it("says when top-k cuts through equal scores, and how many of them it keeps", () => {
    expect(topKTie([2, 1, 1, 1, 0.5], 2)).toEqual({ tied: 3, kept: 1 });
    expect(topKTie([2, 1, 1, 1, 0.5], 4)).toBeNull();
    expect(topKTie([2, 1, 1, 1, 0.5], null)).toBeNull();
    expect(topKTie([1, 1, 1], 5)).toBeNull();
  });

  it("orders ties by score, then by the lowest id, as sampling.candidates does", () => {
    const row = reference.ties.logits;
    const probs = row.map(() => 1 / row.length);
    expect(likeliestFirst(probs, row)).toEqual([0, 1, 2, 3, 4, 5]);
    expect([...topKKeep(row, 2)].map((kept, id) => (kept ? id : -1)).filter(id => id >= 0)).toEqual([0, 1]);
  });

  it("prints 100% only for exactly 1, so a running total just short of it is not read as complete", () => {
    expect(probability(1)).toBe("100%");
    expect(probability(0.9996)).toBe("over 99.9%");
    expect(probability(0.9994)).toBe("99.9%");
    expect(probability(0.00005)).toBe("under 0.01%");
    expect(probability(0)).toBe("0%");
  });

  it("keeps every token at top-p 1 without reading the running total", () => {
    const probs = [0.5, 0.25, 0.25 - 1e-12];
    expect(topPKeep(probs, 1, [3, 2, 1]).every(Boolean)).toBe(true);
  });

  it("is greedy below a temperature of 0.0001: one token left, entropy 0, nothing cut", () => {
    const greedy = distribution(logits, { temperature: 0, top_k: null, top_p: 1 });
    expect(greedy.tokensLeft).toBe(1);
    expect(greedy.entropy).toBe(0);
    expect(greedy.massCut).toBe(0);
    expect(greedy.topProbability).toBe(1);
  });
});

describe("the seed measures against the server's summaries", () => {
  const seeds = fixture.records["8"].result as unknown as SeedsResult;
  it.each(seeds.by_setting.map(entry => [entry.settings.temperature, entry] as const))("give the server's numbers at temperature %s", (_, entry) => {
    const tokens = entry.replies.map(reply => reply.tokens);
    expect(distinctReplies(tokens)).toBe(entry.summary.distinct_replies);
    expect(distinct2(tokens)).toBeCloseTo(entry.summary.distinct_2!, 12);
    expect(firstDifference(tokens)).toBe(entry.summary.first_difference);
    const shares = tokens.map(repeated4gramShare);
    expect(median(shares)).toBeCloseTo(entry.summary.repeated_4gram_share!.median, 12);
    expect(Math.min(...shares)).toBeCloseTo(entry.summary.repeated_4gram_share!.min, 12);
    const surprise = entry.replies.map(reply => meanSurpriseBits(reply.log_probabilities));
    expect(median(surprise)).toBeCloseTo(entry.summary.mean_surprise_bits!.median, 12);
    expect(Math.max(...surprise)).toBeCloseTo(entry.summary.mean_surprise_bits!.max, 12);
  });

  it("counts a 4-gram as repeated only when the same run started earlier in the reply", () => {
    expect(repeated4gramShare([1, 2, 3, 1, 2, 3, 1, 2, 3])).toBeCloseTo(3 / 6, 12);
    expect(repeated4gramShare([1, 2, 3, 4, 5, 6, 7, 8])).toBe(0);
    expect(distinct2([[1, 2, 1, 2], [1, 2]])).toBeCloseTo(2 / 4, 12);
  });
});
