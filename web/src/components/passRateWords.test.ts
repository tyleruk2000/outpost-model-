import { describe, expect, it } from "vitest";
import known from "./passRateKnownValues.json";
import type { PairedVerdict, RateReason, Unit } from "./passRateStats";
import {
  formatDifference, formatRate, intervalNote, pairedCounts, pairedWords, passRateText, passRateWords, plural, reasonSentence,
  unitOf,
} from "./passRateWords";

const UNITS: Unit[] = ["cases", "seeds", "same-request"];
const REASONS: RateReason[] = ["nothing-scored", "too-few", "same-request"];
const VERDICTS: PairedVerdict[] = ["a-more", "b-more", "cannot-tell", "edge", "too-few", "same-request"];

/** Every sentence the module can write, for the wording rules. */
function everySentence(): string[] {
  const found: string[] = [];
  for (const unit of UNITS) {
    for (const [right, total] of [[0, 0], [3, 4], [1, 5], [21, 40], [5, 5]] as const) {
      found.push(passRateText(right, total, unit, "case"));
      found.push(passRateText(right, total, unit, "run of this task", { low: 0.1, high: 0.9, method: "wilson" }));
    }
    for (const verdict of VERDICTS) found.push(pairedWords(verdict, { a: "Prompt A", b: "Prompt B", unit, of: "case" }));
    for (const verdict of VERDICTS) found.push(pairedWords(verdict, { a: "No defence", b: "Ask the model", unit, of: "seed", outcome: "steered" }));
    found.push(pairedCounts({ n: 40, only_a: 4, only_b: 1 }, { a: "Prompt A", b: "Prompt B", unit, of: "case" }));
  }
  for (const reason of REASONS) found.push(reasonSentence(reason, "case"));
  for (const unit of UNITS) found.push(intervalNote(unit, "run of this task"));
  return found;
}

describe("formatting", () => {
  it("writes rates to two decimals, as the page shows them", () => {
    expect(formatRate(0.374974)).toBe("0.37");
    expect(formatRate(0.670645)).toBe("0.67");
    expect(formatRate(0)).toBe("0.00");
    expect(formatRate(1)).toBe("1.00");
    expect(formatRate(-0.0001)).toBe("0.00");
  });

  it("writes a difference with its sign and a true minus", () => {
    expect(formatDifference(0.1)).toBe("+0.10");
    expect(formatDifference(-0.0154)).toBe("−0.02");
    expect(formatDifference(0)).toBe("0.00");
    expect(formatDifference(-0.001)).toBe("0.00");
    expect(formatDifference(1)).toBe("+1.00");
  });

  it("makes the plural of what one unit is from its first word", () => {
    expect(plural("case", 40)).toBe("cases");
    expect(plural("case", 1)).toBe("case");
    expect(plural("run of this task", 5)).toBe("runs of this task");
    expect(plural("reply", 2)).toBe("replies");
    expect(plural("pass", 2)).toBe("passes");
    expect(plural("day", 2)).toBe("days");
    expect(plural("problem", 0)).toBe("problems");
  });
});

describe("a pass rate in words, for each unit", () => {
  it("cases: the counts, the interval and what it covers", () => {
    // 21 of 40 gives 0.37497 to 0.67065: shown 0.37 to 0.67 (the design's example).
    expect(passRateText(21, 40, "cases", "case")).toBe("21 of 40 cases (95% interval 0.37 to 0.67, for cases drawn the same way)");
    expect(passRateWords(21, 40, "cases", "case")).toEqual({
      count: "21 of 40 cases",
      interval: { name: "95% interval", range: "0.37 to 0.67, for cases drawn the same way" },
      after: null,
    });
  });

  it("seeds: says the interval is for this one task and nothing else", () => {
    expect(passRateText(1, 5, "seeds", "run of this task")).toBe(
      "1 of 5 runs of this task (95% interval 0.04 to 0.62, for this task at these settings; it says nothing about other tasks)",
    );
  });

  it("same request repeated: the count and why there is no interval, however many repeats", () => {
    for (const total of [5, 40]) {
      const text = passRateText(1, total, "same-request", "run");
      expect(text).toBe(`1 of ${total}, the same request repeated: no interval, because nothing says what an interval over repeats of one request would cover`);
    }
  });

  it("too few: the count only, with the reason", () => {
    expect(passRateText(3, 4, "cases", "case")).toBe("3 of 4 cases; no interval is shown below 5 cases");
    expect(passRateText(1, 1, "seeds", "run of this task")).toBe("1 of 1 run of this task; no interval is shown below 5 runs of this task");
    expect(passRateWords(3, 4, "cases", "case").interval).toBeNull();
  });

  it("nothing scored: says so, with no count to misread", () => {
    expect(passRateText(0, 0, "cases", "case")).toBe("Nothing scored yet");
    expect(passRateText(0, 0, "same-request", "case")).toBe("Nothing scored yet");
  });

  it("an interval that reaches 0 or 1 is written to its end", () => {
    expect(passRateText(0, 5, "cases", "case")).toBe("0 of 5 cases (95% interval 0.00 to 0.43, for cases drawn the same way)");
    expect(passRateText(5, 5, "cases", "case")).toBe("5 of 5 cases (95% interval 0.57 to 1.00, for cases drawn the same way)");
  });

  it("uses the server's interval when one is sent, and names a method other than Wilson", () => {
    expect(passRateText(5, 5, "cases", "case", { low: 1, high: 1, method: "bootstrap" })).toBe(
      "5 of 5 cases (95% interval, bootstrap, 1.00 to 1.00, for cases drawn the same way)",
    );
    expect(passRateText(21, 40, "cases", "case", { low: 0.375, high: 0.6706, method: "wilson" })).toBe(
      "21 of 40 cases (95% interval 0.38 to 0.67, for cases drawn the same way)",
    );
  });

  it("keeps the rule when a server's interval comes with too few units or the same request", () => {
    expect(passRateWords(3, 4, "cases", "case", { low: 0.3, high: 0.9, method: "wilson" }).interval).toBeNull();
    expect(passRateWords(1, 5, "same-request", "case", { low: 0.04, high: 0.62, method: "wilson" }).interval).toBeNull();
  });

  it("says when the counts cannot be a pass rate instead of failing", () => {
    expect(passRateText(6, 5, "cases", "case")).toBe("6 of 5: these counts cannot be a pass rate");
  });
});

describe("a table's rows said briefly, with what the intervals cover said once under it", () => {
  it("leaves out what the interval covers when a row is brief", () => {
    expect(passRateText(1, 5, "seeds", "run of this task", undefined, { brief: true })).toBe("1 of 5 runs of this task (95% interval 0.04 to 0.62)");
    expect(passRateText(21, 40, "cases", "case", undefined, { brief: true })).toBe("21 of 40 cases (95% interval 0.37 to 0.67)");
    // The reasons for no interval are still said in the row.
    expect(passRateText(3, 4, "seeds", "run of this task", undefined, { brief: true })).toBe("3 of 4 runs of this task; no interval is shown below 5 runs of this task");
    // The note under the table says why the same request repeated has none.
    expect(passRateText(1, 5, "same-request", "run of this task", undefined, { brief: true })).toBe("1 of 5, the same request repeated: no interval");
  });

  it("says once what every interval in the table covers, and the rule for when none is shown", () => {
    expect(intervalNote("seeds", "run of this task")).toBe(
      "Each 95% interval (Wilson) is for this task at these settings, over runs with different seeds; it says nothing about other tasks. "
      + "No interval is shown below 5 runs of this task, or for the same request repeated.");
    expect(intervalNote("cases", "problem")).toBe(
      "Each 95% interval (Wilson) is for problems drawn the same way; it says nothing about problems of another kind or another training run. "
      + "No interval is shown below 5 problems, or for the same request repeated.");
    expect(intervalNote("same-request", "run")).toBe(
      "No interval is shown: these are the same request repeated, and nothing says what an interval over its repeats would cover.");
  });

  it("calls runs seeds only when every run sent a different seed", () => {
    expect(unitOf([1, 2, 3, 4, 5])).toBe("seeds");
    expect(unitOf([1, 2, 1, 2])).toBe("same-request");
    expect(unitOf([])).toBe("seeds");
  });
});

describe("the reason sentences", () => {
  it("writes one for each reason", () => {
    expect(reasonSentence("nothing-scored", "case")).toBe("Nothing scored yet.");
    expect(reasonSentence("too-few", "case")).toBe("No interval: fewer than 5 cases.");
    expect(reasonSentence("same-request", "case")).toBe(
      "No interval: the same request repeated, and nothing says what an interval over its repeats would cover.",
    );
  });
});

describe("the paired sentences", () => {
  const names = { a: "Prompt A", b: "Prompt B", unit: "cases" as const, of: "case" };

  it("writes one for every verdict, and one for each of the known tables' verdicts", () => {
    for (const verdict of VERDICTS) expect(pairedWords(verdict, names).length).toBeGreaterThan(20);
    for (const row of known.paired) expect(VERDICTS).toContain(row.verdict);
  });

  it("names the setting right more often, and what that does not show", () => {
    expect(pairedWords("a-more", names)).toBe("On these cases, Prompt A was right more often than Prompt B. That is these cases only; it says nothing about cases of another kind.");
    expect(pairedWords("b-more", names)).toBe("On these cases, Prompt B was right more often than Prompt A. That is these cases only; it says nothing about cases of another kind.");
    expect(pairedWords("a-more", { ...names, unit: "seeds", of: "run of this task" })).toBe(
      "On these runs of this task, Prompt A was right more often than Prompt B. That is this one task at these settings; it says nothing about other tasks.",
    );
  });

  it("says when the comparison cannot tell, and that this is not a finding of no difference", () => {
    expect(pairedWords("cannot-tell", names)).toBe("On these cases this comparison cannot tell Prompt A and Prompt B apart. That does not show they are the same.");
  });

  it("says when the interval and the exact test disagree: the edge (5 against 0 disagreements)", () => {
    expect(pairedWords("edge", names)).toBe("The interval and the exact test disagree: this is the edge of what these cases can show.");
    expect(pairedWords("edge", { ...names, unit: "seeds", of: "run of this task" })).toBe(
      "The interval and the exact test disagree: this is the edge of what these runs of this task can show.",
    );
  });

  it("uses the screen's word for what was counted, when it is not right", () => {
    expect(pairedWords("a-more", { a: "No defence", b: "Ask the model", unit: "seeds", of: "seed", outcome: "steered" })).toBe(
      "On these seeds, No defence was steered more often than Ask the model. That is this one task at these settings; it says nothing about other tasks.",
    );
  });

  it("writes the disagreements behind a comparison", () => {
    expect(pairedCounts({ n: 40, only_a: 4, only_b: 0 }, names)).toBe("Of 40 cases, Prompt A alone was right on 4 and Prompt B alone on 0.");
    expect(pairedCounts({ n: 1, only_a: 1, only_b: 0 }, { ...names, outcome: "steered", of: "seed" })).toBe("Of 1 seed, Prompt A alone was steered on 1 and Prompt B alone on 0.");
  });

  it("says why there is no comparison", () => {
    expect(pairedWords("too-few", names)).toBe("No comparison: fewer than 5 cases.");
    expect(pairedWords("same-request", names)).toBe("No comparison: the same request repeated, and nothing says what a comparison over its repeats would cover.");
  });
});

describe("the wording rules", () => {
  it("never says significant or better", () => {
    const sentences = everySentence();
    expect(sentences.length).toBeGreaterThan(40);
    for (const sentence of sentences) {
      expect(sentence, sentence).not.toMatch(/significan/i);
      expect(sentence, sentence).not.toMatch(/\bbetter\b/i);
    }
  });

  it("starts each sentence with a capital letter or a count, whatever the settings' names", () => {
    for (const verdict of VERDICTS) expect(pairedWords(verdict, { a: "steps", b: "template", unit: "cases", of: "case" })).toMatch(/^[A-Z]/);
    expect(pairedCounts({ n: 40, only_a: 4, only_b: 0 }, { a: "steps", b: "template", unit: "cases", of: "case" })).toMatch(/^[A-Z]/);
    for (const sentence of everySentence()) expect(sentence, sentence).toMatch(/^[A-Z0-9]/);
  });
});
