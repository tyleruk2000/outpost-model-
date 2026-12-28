/**
 * Every figure the page shows from the real runs recomputes from gatewayEvidence.json's
 * rows a second way: from the server's own summary of each experiment (which the server's
 * tests recompute from the same log lines), so the page's arithmetic and the server's agree.
 */
import { describe, expect, it } from "vitest";
import text from "./gatewayEvidence.json?raw";
import { burstRuns, cacheRuns, curlStep, EVIDENCE, fallbackRuns, loadWords, sendSteps, stepNamed, timeLimitRuns } from "./gatewayEvidence";

type Summary = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
const summary = (run: { step: { experiment: unknown } }) => (run.step.experiment as { summary: Summary }).summary;
const sentAttempts = (s: Summary) => (s.rows as { attempts: { ended: string }[] }[])
  .reduce((n, r) => n + r.attempts.filter(a => a.ended !== "injected" && a.ended !== "refused_by_lab").length, 0);

describe("the real runs", () => {
  it("are real, dated, of both models with their digests, and name no folder or person", () => {
    for (const mark of ["/Users/", "/private/", "/home/"]) expect(text).not.toContain(mark);
    expect(EVIDENCE.about.date).toMatch(/^\d{1,2} [A-Z][a-z]+ \d{4}$/);
    expect(EVIDENCE.about.models.map(m => m.name).sort()).toEqual(["qwen3:0.6b", "qwen3:1.7b"]);
    for (const m of EVIDENCE.about.models) expect(m.digest).toMatch(/^[0-9a-f]{64}$/);
  });

  it("give the load range the steps' own readings make, and say the machine was busy", () => {
    const ones = EVIDENCE.steps.flatMap(s => [s.load_before?.[0], s.load_after?.[0]]).filter((v): v is number => v != null);
    expect(EVIDENCE.about.load).toEqual({ lowest: Math.min(...ones), highest: Math.max(...ones) });
    expect(EVIDENCE.about.busy).toContain(`between ${Math.min(...ones)} and ${Math.max(...ones)}`);
    expect(EVIDENCE.about.busy).toMatch(/busy/);
    expect(loadWords({ ...EVIDENCE.steps[0]!, load_before: [1, 2, 3], load_after: [1, 2, 3] })).toBe("1");
    expect(loadWords({ ...EVIDENCE.steps[0]!, load_before: [1, 2, 3], load_after: [2, 2, 3] })).toBe("1 to 2");
    expect(loadWords({ ...EVIDENCE.steps[0]!, load_before: null, load_after: null })).toBe("not read");
  });

  it("cache: the miss and the hits are the server's summary's, and only the miss reached the model", () => {
    const runs = cacheRuns();
    expect(runs).toHaveLength(2);
    for (const run of runs) {
      const s = summary(run);
      expect(run.missMs).toBe(s.miss_ms);
      expect(run.hitMs).toEqual(s.hit_ms);
      expect(run.reachedModel).toBe(sentAttempts(s));
      expect(run.reachedModel).toBe(1);
      expect(run.requests).toBe(5);
      expect(run.missLoadNs).toBe(s.rows[0].attempts[0].load_duration);
    }
  });

  it("burst: admitted, refused, the span and the times added up are the server's summary's", () => {
    const runs = burstRuns();
    expect(runs.map(r => r.capacity)).toEqual([3, 8]);
    for (const run of runs) {
      const s = summary(run);
      expect([run.admitted, run.refused, run.size]).toEqual([s.admitted, s.limited, s.size]);
      expect(run.reachedModel).toBe(sentAttempts(s));
      expect(run.spanMs).toBe(s.parallel.span_ms);
      expect(Math.round(run.attemptMsAdded * 10) / 10).toBeCloseTo(s.parallel.attempt_ms_added, 1);
      expect(run.workingNsAdded).toBe(s.parallel.ollama_working_ns_added);
    }
  });

  it("fallback: the baseline, the time lost and the fallback's load are the server's summary's", () => {
    const runs = fallbackRuns();
    expect(runs.map(r => r.failure)).toEqual(["time", "time", "injected", "injected"]);
    for (const run of runs) {
      const s = summary(run);
      expect([run.baselineMs, run.withFallbackMs, run.fallbackLoadNs, run.fellBack]).toEqual([s.baseline_ms, s.with_fallback_ms, s.fallback_load_duration, s.fell_back]);
      if (s.time_lost_ms != null) expect(run.firstEndedMs).toBe(s.time_lost_ms);
      expect(run.reachedModel).toBe(sentAttempts(s));
      expect(run.checksPassed).toBe(s.rows.every((r: Summary) => r.check?.passed === true));
    }
    // The injected failure sent nothing to the first model: one fewer attempt reached Ollama.
    expect(runs.filter(r => r.failure === "injected").every(r => r.reachedModel === 2)).toBe(true);
  });

  it("time limit: where the attempt ended and the probe's times are the server's summary's", () => {
    const [run] = timeLimitRuns();
    const s = summary(run!);
    expect([run!.limitS, run!.endedMs, run!.timedOut, run!.probeMs, run!.probeTotalNs, run!.probeLoadNs])
      .toEqual([s.limit_s, s.ended_ms, s.timed_out, s.probe_wall_ms, s.probe_total_duration, s.probe_load_duration]);
  });

  it("sends and curl: the headers' cache states are the lines' own, and the seed pairs compare the replies' text", () => {
    for (const send of sendSteps()) {
      expect(send.headers["x-gateway-cache"]).toBe(send.line.cache);
      expect(send.headers["x-gateway-request"]).toBe(send.line.id);
    }
    const curl = curlStep()!;
    expect(curl.headers["x-gateway-request"]).toBe(curl.line!.id);
    for (const pair of ["seeded", "unseeded"] as const) {
      const [a, b] = [stepNamed(`${pair}-1`), stepNamed(`${pair}-2`)] as { reply_text: string }[];
      expect(EVIDENCE.seed[pair]!.same_text).toBe(a!.reply_text === b!.reply_text);
    }
  });
});
