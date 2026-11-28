import { describe, expect, it } from "vitest";
import type { Candidate } from "../../api/types";
import { describeOdds, formatPercent, mergeOdds } from "./odds";

const c = (id: number, text: string, prob: number, logit = 0): Candidate => ({ id, text, prob, logit });
const raw = [c(1, " the", 0.31, 5), c(2, " a", 0.2, 4.5), c(3, " of", 0.1, 3.8), c(4, " to", 0.05, 3)];

describe("formatPercent", () => {
  it("writes probabilities as whole percentages, and tiny ones as under 1%", () => {
    expect(formatPercent(0.314)).toBe("31%");
    expect(formatPercent(0.004)).toBe("<1%");
    expect(formatPercent(0)).toBe("0%");
    expect(formatPercent(1)).toBe("100%");
  });
});

describe("describeOdds", () => {
  it("says a temperature below 1 sharpens, with the top token's change", () => {
    const adjusted = [c(1, " the", 0.58), c(2, " a", 0.25), c(3, " of", 0.05), c(4, " to", 0.01)];
    expect(describeOdds(raw, adjusted, 0.5, null, 100)).toBe('Temperature 0.5 sharpens the odds: the top token " the" went from 31% to 58%.');
  });

  it("says a temperature above 1 flattens", () => {
    const adjusted = [c(1, " the", 0.18), c(2, " a", 0.15), c(3, " of", 0.1), c(4, " to", 0.08)];
    expect(describeOdds(raw, adjusted, 1.5, 0, 100)).toBe('Temperature 1.5 flattens the odds: the top token " the" went from 31% to 18%.');
  });

  it("says temperature 0 is greedy", () => {
    const adjusted = [c(1, " the", 1), c(2, " a", 0), c(3, " of", 0), c(4, " to", 0)];
    expect(describeOdds(raw, adjusted, 0, 3, 100)).toBe('Temperature 0 is greedy: the top token " the" gets all the probability (the model gave it 31%), and every other token gets none.');
  });

  it("says what top-k cut off", () => {
    const adjusted = [c(1, " the", 0.51), c(2, " a", 0.33), c(3, " of", 0.16), c(4, " to", 0)];
    expect(describeOdds(raw, adjusted, 1, 3, 100)).toBe(
      'Top-k 3 keeps only the 3 likeliest tokens (the rest had 39% between them, now 0%): the top token " the" went from 31% to 51%.',
    );
  });

  it("says when nothing changed", () => {
    expect(describeOdds(raw, raw, 1, null, 100)).toBe("Temperature 1 and no top-k: these are the model's own probabilities.");
    expect(describeOdds(raw, raw, 1, 500, 100)).toBe("Temperature 1 and no top-k: these are the model's own probabilities.");
  });
});

describe("mergeOdds", () => {
  it("pairs each adjusted candidate with its raw probability", () => {
    const adjusted = [c(2, " a", 0.6), c(1, " the", 0.4)];
    expect(mergeOdds(raw, adjusted)).toEqual([
      { id: 2, text: " a", adjusted: 0.6, raw: 0.2 },
      { id: 1, text: " the", adjusted: 0.4, raw: 0.31 },
    ]);
  });
});
