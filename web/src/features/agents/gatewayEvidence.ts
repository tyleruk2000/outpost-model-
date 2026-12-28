/**
 * The figures "Measured on a busy computer" shows, worked out from gatewayEvidence.json's
 * rows (made by `python -m modellab.agents.gateway.evidence`, server tests check its shape
 * and recompute each experiment's summary from its log lines). Every figure here is read
 * from a row or a log line of that file; gatewayEvidence.test.ts recomputes each one from
 * the rows a second way, so the page cannot say more than the runs showed.
 *
 * "Reached the model" counts attempts the gateway sent to Ollama: every attempt in a line
 * except one the lab refused itself before sending it (`injected`, `refused_by_lab`). An
 * attempt that ended at its time limit was sent, so it counts.
 */
import raw from "./gatewayEvidence.json";
import type { LogLine } from "./gatewayApi";

type Load = [number, number, number] | null;
interface Settings { cache: { on: boolean; ttl_seconds: number }; limit: { capacity: number; refill_seconds: number };
  limits: { attempt_seconds: number; overall_seconds: number }; route: { first: { name: string }; fallback: { name: string } | null } }
interface Base { name: string; label: string; settings: Settings; at: string; load_before: Load; load_after: Load }
export interface ExperimentStep extends Base {
  kind: "experiment";
  experiment: { id: string; kind: "cache" | "burst" | "fallback" | "time_limit"; options: Record<string, unknown>; state: string;
    steps: { role: string; request: string; k?: number; offset_ms?: number }[] };
  lines: LogLine[];
}
export interface SendStep extends Base { kind: "send"; status: number; headers: Record<string, string>; reply_text: string | null; line: LogLine }
export interface CurlStep extends Base { kind: "curl"; status: number; headers: Record<string, string>; time_total_s: number | null; line: LogLine | null }
export type Step = ExperimentStep | SendStep | CurlStep;
export interface Evidence {
  about: { what: string; date: string; machine: string; busy: string; made_by: string; ollama: { version: string; local_only: boolean };
    models: { name: string; digest: string; parameter_size: string | null; quantization: string | null }[];
    load: { lowest: number | null; highest: number | null } };
  steps: Step[];
  seed: Record<"seeded" | "unseeded", { same_key: boolean; both_reached_the_model: boolean; same_text: boolean | null } | null>;
}

export const EVIDENCE = raw as unknown as Evidence;

const NOT_SENT = new Set(["injected", "refused_by_lab"]);
export const reached = (lines: LogLine[]) => lines.reduce((n, l) => n + l.attempts.filter(a => !NOT_SENT.has(a.ended)).length, 0);
const load1 = (load: Load) => load?.[0] ?? null;

/** One step's 1-minute load before and after, as the page writes it. */
export const loadWords = (step: Base) => {
  const [a, b] = [load1(step.load_before), load1(step.load_after)];
  return a == null && b == null ? "not read" : a === b ? `${a}` : `${a ?? "not read"} to ${b ?? "not read"}`;
};

const experimentSteps = (e: Evidence, kind: ExperimentStep["experiment"]["kind"]) =>
  e.steps.filter((s): s is ExperimentStep => s.kind === "experiment" && s.experiment.kind === kind);
const lineOf = (s: ExperimentStep, role: string) => {
  const id = s.experiment.steps.find(x => x.role === role)?.request;
  return s.lines.find(l => l.id === id) ?? null;
};
const rolesOf = (s: ExperimentStep, role: string) =>
  s.experiment.steps.filter(x => x.role === role).map(x => s.lines.find(l => l.id === x.request)!).filter(Boolean);

export interface CacheRun { step: ExperimentStep; missMs: number | null; missLoadNs: number | null; hitMs: number[]; requests: number; reachedModel: number }
export function cacheRuns(e = EVIDENCE): CacheRun[] {
  return experimentSteps(e, "cache").map(step => {
    const miss = lineOf(step, "miss");
    return { step, missMs: miss?.gateway_ms ?? null, missLoadNs: miss?.attempts[0]?.timings_ns?.load_duration ?? null,
      hitMs: rolesOf(step, "hit").filter(l => l.outcome === "cached").map(l => l.gateway_ms),
      requests: step.lines.length, reachedModel: reached(step.lines) };
  });
}

export interface BurstRun { step: ExperimentStep; capacity: number; size: number; admitted: number; refused: number; reachedModel: number;
  slowestAdmittedMs: number | null; refusedMs: number[]; spanMs: number | null; attemptMsAdded: number; workingNsAdded: number }
export function burstRuns(e = EVIDENCE): BurstRun[] {
  return experimentSteps(e, "burst").map(step => {
    const admitted = step.lines.filter(l => l.outcome !== "limited");
    const refused = step.lines.filter(l => l.outcome === "limited");
    const offset = new Map(step.experiment.steps.map(s => [s.request, s.offset_ms ?? 0]));
    const sent = admitted.flatMap(l => l.attempts.filter(a => !NOT_SENT.has(a.ended)).map(a => ({ l, a })));
    const starts = sent.map(({ l, a }) => offset.get(l.id)! + a.started_ms), ends = sent.map(({ l, a }) => offset.get(l.id)! + a.ended_ms);
    return { step, capacity: step.settings.limit.capacity, size: step.lines.length, admitted: admitted.length, refused: refused.length,
      reachedModel: reached(step.lines), slowestAdmittedMs: admitted.length ? Math.max(...admitted.map(l => l.gateway_ms)) : null,
      refusedMs: refused.map(l => l.gateway_ms), spanMs: sent.length ? Math.round((Math.max(...ends) - Math.min(...starts)) * 10) / 10 : null,
      attemptMsAdded: sent.reduce((n, { a }) => n + (a.wall_ms ?? 0), 0),
      workingNsAdded: sent.reduce((n, { a }) => n + (a.timings_ns?.prompt_eval_duration ?? 0) + (a.timings_ns?.eval_duration ?? 0), 0) };
  });
}

export interface FallbackRun { step: ExperimentStep; failure: "time" | "injected"; baselineMs: number | null; withFallbackMs: number | null;
  firstEnded: string | null; firstEndedMs: number | null; fallbackLoadNs: number | null; baselineLoadNs: number | null;
  fellBack: boolean; checksPassed: boolean; reachedModel: number }
export function fallbackRuns(e = EVIDENCE): FallbackRun[] {
  return experimentSteps(e, "fallback").map(step => {
    const base = lineOf(step, "direct_to_fallback"), main = lineOf(step, "fallback");
    const first = main?.attempts[0] ?? null, last = main && main.attempts.length > 1 ? main.attempts[main.attempts.length - 1]! : null;
    return { step, failure: step.experiment.options.failure as "time" | "injected", baselineMs: base?.gateway_ms ?? null,
      withFallbackMs: main?.gateway_ms ?? null, firstEnded: first?.ended ?? null, firstEndedMs: first?.ended_ms ?? null,
      fallbackLoadNs: last?.timings_ns?.load_duration ?? null, baselineLoadNs: base?.attempts[0]?.timings_ns?.load_duration ?? null,
      fellBack: main?.outcome === "answered_by_fallback", checksPassed: [base, main].every(l => l?.check?.passed === true),
      reachedModel: reached(step.lines) };
  });
}

export interface TimeLimitRun { step: ExperimentStep; limitS: number | null; endedMs: number | null; timedOut: boolean; probeMs: number | null;
  probeTotalNs: number | null; probeLoadNs: number | null; reachedModel: number }
export function timeLimitRuns(e = EVIDENCE): TimeLimitRun[] {
  return experimentSteps(e, "time_limit").map(step => {
    const long = lineOf(step, "long"), probe = lineOf(step, "probe");
    const a = long?.attempts[0] ?? null, p = probe?.attempts[0] ?? null;
    return { step, limitS: a?.limit_s ?? null, endedMs: a?.ended_ms ?? null, timedOut: long?.outcome === "timed_out",
      probeMs: p?.wall_ms ?? null, probeTotalNs: p?.timings_ns?.total_duration ?? null, probeLoadNs: p?.timings_ns?.load_duration ?? null,
      reachedModel: reached(step.lines) };
  });
}

export const sendSteps = (e = EVIDENCE) => e.steps.filter((s): s is SendStep => s.kind === "send");
export const curlStep = (e = EVIDENCE) => e.steps.find((s): s is CurlStep => s.kind === "curl") ?? null;
export const stepNamed = (name: string, e = EVIDENCE) => e.steps.find(s => s.name === name) ?? null;
