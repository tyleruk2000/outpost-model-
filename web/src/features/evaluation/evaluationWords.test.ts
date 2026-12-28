import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import spike from "../../../../server/tests/fixtures/evaluation_spike_endings.json";
import * as words from "./evaluationWords";
import { loadSentence, notOkSentence, otherWorkSentence, progressLine, seedSentence, SPIKE, SPIKE_ENDINGS } from "./evaluationWords";

const design = readFileSync("../docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md", "utf8").replace(/\s+/g, " ");

describe("the spike's figures", () => {
  it("are the design's table, row for row", () => {
    for (const row of SPIKE.rows) {
      expect(design).toContain(`| ${row.model} | ${row.prompt} | ${row.strict} | ${row.tolerant} | ${row.anywhere} | ${row.calls} |`);
    }
    expect(design).toContain(`Prompt **short**: "${SPIKE.prompts.short}"`);
    expect(design).toContain(`Prompt **steps**: "${SPIKE.prompts.steps}"`);
  });

  it("quote endings the server's fixture holds, with each scorer's outcome there", () => {
    for (const shown of SPIKE_ENDINGS) {
      const kept = spike.endings.find(e => e.ending === shown.ending && e.expected === shown.expected);
      expect(kept, shown.ending).toBeDefined();
      expect([kept!.strict, kept!.tolerant, kept!.anywhere]).toEqual([shown.strict, shown.tolerant, shown.anywhere]);
      // Each is one on which the scorers disagree.
      expect(new Set([shown.strict, shown.tolerant, shown.anywhere]).size).toBeGreaterThan(1);
    }
  });
});

describe("the run's sentences", () => {
  it("count the calls held, from the store, sent and not ok", () => {
    expect(progressLine({ held: 118, calls: 320, from_store: 64, sent: 54, not_ok: [] })).toBe("118 of 320 calls; 64 from the saved replies, 54 sent.");
    expect(progressLine({ held: 3, calls: 12, from_store: 0, sent: 3, not_ok: [{} as never, {} as never] })).toBe("3 of 12 calls; 0 from the saved replies, 3 sent; 2 did not end ok.");
  });

  it("say the load and, above the core count, what it means for the times", () => {
    expect(loadSentence({ load_1m: 3.2, cores: 12 }, { load_1m: 4, cores: 12 })).toBe("The machine’s one-minute load average was at the start 3.2, at the end 4.0 on 12 cores.");
    expect(loadSentence({ load_1m: 73.39, cores: 12 }, null)).toMatch(/at the start 73\.4 on 12 cores\. That is above the core count/);
    expect(loadSentence(null, null)).toBeNull();
  });

  it("say which seed an interval uses and over which cases", () => {
    expect(seedSentence([1], { cases: 12, planned: 12 })).toBe("Each pass rate and its interval takes one outcome per case, at the setting’s smallest seed (seed 1), because calls of one case at several seeds are not independent. They are over 12 of the 12 planned tuning cases, the ones every setting has finished.");
    expect(seedSentence([], { cases: 0, planned: 1 })).toBe("Nothing is scored on 0 of the 1 planned tuning case, the ones every setting has finished.");
    expect(notOkSentence(0)).toBe("Every call held ended ok, so none is left out.");
    expect(notOkSentence(3)).toBe("3 calls did not end ok and are left out of every count and pass rate.");
    expect(otherWorkSentence(0)).toBeNull();
    expect(otherWorkSentence(1)).toMatch(/^1 call was sent while other lab work/);
  });

  it("never call a result significant or better", () => {
    const text = JSON.stringify(Object.values(words).filter(v => typeof v !== "function")) + Object.values(words).filter(v => typeof v === "function").map(String).join("");
    expect(text).not.toMatch(/significan|better/i);
  });
});
