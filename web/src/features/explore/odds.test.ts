import { describe, expect, it } from "vitest";
import type { Candidate } from "../../api/types";
import { compareOdds, describeChange, describeDamage, describeOdds, formatAtMost, formatBound, formatPercent, mergeOdds, softmaxByHand } from "./odds";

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

describe("comparing the whole model with the damaged one", () => {
  const after = [c(2, " a", 0.4), c(5, " in", 0.2), c(1, " the", 0.104)];

  it("lists the whole model's candidates first, then the damaged model's new ones, with both probabilities where known", () => {
    expect(compareOdds(raw, after)).toEqual([
      { id: 1, text: " the", before: 0.31, after: 0.104 },
      { id: 2, text: " a", before: 0.2, after: 0.4 },
      { id: 3, text: " of", before: 0.1, after: null },
      { id: 4, text: " to", before: 0.05, after: null },
      { id: 5, text: " in", before: null, after: 0.2 },
    ]);
  });

  it("says what happened to the top token, and names the new one", () => {
    expect(describeDamage(raw, after)).toBe(
      'With these parts switched off, the whole model\'s top token " the" went from 31% to 10%. The damaged model\'s top token is now " a", at 40%.',
    );
    expect(describeDamage(raw, [c(1, " the", 0.5)])).toBe('With these parts switched off, the whole model\'s top token " the" went from 31% to 50%. It is still the damaged model\'s top token.');
  });

  it("says only what the lists tell of a token that dropped out of them", () => {
    // Rounded up: a bound never understates.
    expect(describeChange(raw, after, 3)).toBe('" of" went from 10% to at most 11%, no longer among the 3 likeliest.');
    expect(describeChange(raw, [c(1, " the", 0.9), c(2, " a", 0.004)], 3)).toBe('" of" went from 10% to under 1%, no longer among the 2 likeliest.');
    expect(describeChange(raw, after, 5)).toBe('" in" went from at most 5% to 20%.');
  });
});

describe("bounds on a probability not listed", () => {
  it("round up, so they never understate, and never look like a measured value", () => {
    expect(formatAtMost(0.104)).toBe("at most 11%");
    expect(formatAtMost(0.1)).toBe("at most 10%");
    expect(formatAtMost(0.004)).toBe("under 1%");
    expect(formatAtMost(0)).toBe("0%");
    expect(formatBound(0.1504)).toBe("≤ 15.1%");
    expect(formatBound(0.15)).toBe("≤ 15.0%");
    expect(formatBound(0.00004)).toBe("≤ 0.1%");
  });
});

describe("softmaxByHand", () => {
  it("sets the ratio of the two likeliest chances beside e to their score gap", () => {
    // e^0.5 ≈ 1.6487; 0.31 / 0.2 = 1.55 in this made-up list.
    const hand = softmaxByHand(raw, raw);
    expect(hand?.first.id).toBe(1);
    expect(hand?.second.id).toBe(2);
    expect(hand?.gap).toBeCloseTo(0.5);
    expect(hand?.fromScores).toBeCloseTo(Math.exp(0.5));
    expect(hand?.fromChances).toBeCloseTo(1.55);
  });

  it("carries each token's chance after the settings, and has nothing to show without two chances above 0", () => {
    const adjusted = [c(1, " the", 1, 5), c(2, " a", 0, 4.5)];
    expect(softmaxByHand(raw, adjusted)?.second.adjusted).toBe(0);
    expect(softmaxByHand([c(1, " the", 1, 5)], [])).toBeNull();
    expect(softmaxByHand([c(1, " the", 1, 5), c(2, " a", 0, -1)], [])).toBeNull();
  });
});
