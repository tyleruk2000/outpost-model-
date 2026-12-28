/**
 * The evaluation lesson's requests (`server/modellab/evaluation/routes.py`) and the shapes of
 * their replies, as the server's own code writes them (`views.py`, `runner.py`, `plan.py`,
 * `report.py`; `evaluationFixture.json` is made through those routes against the tests'
 * scripted stand-in for Ollama, and only tests import it).
 *
 * Opening the screen, editing a set, planning and reading a report or a run send nothing to
 * Ollama. Connect lists Ollama's models; Start, Resume and the held-out check's Start send
 * calls, each only from a press.
 */
import { useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import type { Paired } from "../../components/passRateStats";

const BASE = "/api/evaluation";

export type Outcome = "right" | "wrong-answer" | "no-answer";
export type ScorerId = "strict" | "tolerant" | "anywhere" | "exact-text";
export const SCORERS: readonly ScorerId[] = ["strict", "tolerant", "anywhere", "exact-text"];
export type Part = "tuning" | "held-out";
export type RunState = "running" | "stopping" | "complete" | "stopped" | "failed" | "interrupted";
/** How a call ended (the Gateway's `upstream.send` outcomes, and `bad_reply` for a reply the lab could not read). */
export type Ended = "ok" | "timed_out" | "not_answering" | "refused" | "server_error" | "too_large" | "bad_reply";

export interface Limits {
  max_sets: number;
  max_cases: number;
  max_prompts: number;
  max_models: number;
  max_seeds: number;
  temperatures: number[];
  num_predict: number[];
  default_num_predict: number;
  max_calls: number;
  max_runs: number;
  max_judge_replies: number;
  max_judge_pairs: number;
  max_reply_bytes: number;
  min_n: number;
  draws: number;
}

export interface StoreSizes {
  replies: number;
  bytes: number;
  max_replies: number;
  max_bytes: number;
}

export interface SetSummary {
  id: string;
  name?: string;
  created?: string;
  cases?: number;
  tuning?: number;
  held_out?: number;
  prompts?: string[];
  own_judge_prompts?: boolean;
  held_out_looks?: number;
  lab_looks?: LabLooks;
  /** A set whose file the lab cannot read. */
  error?: { code: string; message: string };
}

export interface Load {
  load_1m: number | null;
  cores: number | null;
}

export interface Spec {
  kind: "score";
  models: string[];
  prompts: string[];
  seeds: number[];
  temperature: number;
  num_predict?: number;
  cases: "tuning" | "held-out" | "both" | string[];
  first?: number | null;
  digests?: Record<string, string>;
}

export interface Progress {
  calls: number;
  held: number;
  from_store: number;
  sent: number;
  ok: number;
  not_ok: number;
}

export interface RunRecord {
  v: number;
  id: string;
  kind: "score" | "judge";
  set_id: string;
  spec: Spec;
  calls: number;
  saved_at_start: number;
  prompts: Record<string, string>;
  case_ids: string[];
  state: RunState;
  started: string;
  ended: string | null;
  load_start: Load | null;
  load_end: Load | null;
  resumed_from: string | null;
  error: { code: string; message: string; hint?: string | null } | null;
  progress: Progress | null;
}

export interface Overview {
  sets: SetSummary[];
  runs: RunRecord[];
  running: RunView | null;
  store: StoreSizes;
  listed: { name: string; digest: string | null }[] | null;
  /** The other lab work that would share Ollama with a run, by name. */
  others: string[];
  templates: string[];
  starter_prompts: string[];
  scorers: ScorerId[];
  limits: Limits;
}

export interface Case {
  id: string;
  question: string;
  expected: number | string;
  kind: "number" | "text";
  part: Part;
  source?: "generated" | "written";
  edited?: boolean;
}

export interface Prompt {
  id: string;
  system: string;
  examples: { question: string; reply: string }[];
}

export interface CaseSet {
  v: number;
  id: string;
  name: string;
  created: string;
  cases: Case[];
  prompts: Prompt[];
  judge_prompts?: unknown[];
  held_out_looks: number;
}

export interface Connection {
  address: string;
  version: string | null;
  local_only_attested: boolean;
  models: { name: string; digest: string | null; parameter_size: string | null }[];
}

export interface PlanCall {
  n: number;
  case: string;
  prompt: string;
  model: string;
  seed: number;
  saved: boolean;
  part: Part;
}

export interface PlanSummary {
  kind: "score" | "judge";
  spec: Partial<Spec>;
  calls: number;
  saved: number;
  to_send: number;
  estimate: { seconds: number | null; known: boolean; models: Record<string, { median_ms: number | null; calls: number; to_send: number }> };
  max_calls: number;
  refusals: { field: string; message: string }[];
  first_calls: PlanCall[];
}

export interface Line {
  n: number;
  case: string;
  prompt: string;
  model: string;
  digest: string | null;
  seed: number;
  key: string;
  expected: number | string;
  part: Part;
  source: "sent" | "store" | null;
  ended: Ended | null;
  status: number | null;
  wall_ms: number | null;
  fields?: { done_reason?: string | null; prompt_eval_count?: number | null; eval_count?: number | null; load_duration?: number | null } | null;
  cut_off?: boolean;
  other_ollama_work?: string[];
  /** Absent on a held-out case's line: its outcome is shown only through the counted look. */
  scores?: Partial<Record<ScorerId, Outcome | null>>;
}

export interface RunSummary {
  state: RunState;
  calls: number;
  held: number;
  scored: number;
  from_store: number;
  sent: number;
  not_ok: { n: number; case: string; prompt: string; model: string; seed: number; ended: Ended }[];
  cut_off: number;
  other_ollama_work: number;
  load_start: Load | null;
  load_end: Load | null;
  temperature: number | null;
  error: RunRecord["error"];
  stale: number | null;
}

export interface RunView extends RunRecord {
  summary: RunSummary;
  lines: Line[];
}

export interface Rate {
  k: number;
  n: number;
  unit: "cases" | "seeds" | "same-request";
  rate: number | null;
  low: number | null;
  high: number | null;
  shown: boolean;
  reason: "nothing-scored" | "too-few" | "same-request" | null;
  method: string;
}

export interface SettingReport {
  id: string;
  model: string;
  digest: string | null;
  prompt: string;
  temperature: number;
  num_predict: number;
  seeds: number[];
  first_seed: number | null;
  calls: number;
  scored: number;
  cut_off: number;
  other_ollama_work: number;
  scorers: Record<ScorerId, Record<Outcome, number>>;
  disagreements: { case: string; seed: number; key: string; strict: Outcome | null; tolerant: Outcome | null }[];
  rate: Rate;
}

export interface RunInReport extends Omit<RunSummary, "state"> {
  id: string;
  state: RunState;
}

/**
 * How often a set's held-out cases have been looked at anywhere in this lab (`views.lab_looks`):
 * the count follows each case's question and expected answer across every set, kept or deleted.
 * `tuning_elsewhere` counts those cases that are tuning cases of another set kept now, or were in
 * a tuning run's plan anywhere in the lab (remembered after that set is deleted). When the
 * count cannot be read, `error` comes instead of the figures (never a 0).
 */
export type LabLooks = { cases: number; looked: number; least: number; most: number; tuning_elsewhere?: number; error?: undefined }
  | { cases: number; error: { code: string; message: string; hint?: string | null } };

export interface Variance {
  seeds: number;
  cases: number;
  always: number;
  sometimes: number;
  never: number;
  rate: number | null;
  between: number | null;
  within: number | null;
  run_to_run: number | null;
  case_to_case: number | null;
  se_now: number | null;
  se_unlimited_seeds: number | null;
  se_twice_cases: number | null;
  shown: boolean;
  reason: string | null;
}

export interface Bootstrap {
  shown: boolean;
  reason: "too-few" | null;
  low?: number;
  high?: number;
  draws?: number;
  cases: number;
  rates?: number[];
}

export interface LeakEntry {
  copied: string[];
  with: Rate;
  without: Rate;
  copied_right: number;
  copied_scored: number;
}

export interface FullSetting extends SettingReport {
  /** The tuning part's pass rate at the first seed over every case it scored (not only the finished ones). */
  parts: { tuning: Rate };
  variance: Variance;
  repeats: { cases: number; identical: number };
  width: { cases: number; width: number }[];
  leak: LeakEntry | null;
  bootstrap?: Bootstrap;
}

export interface Pair {
  a: string;
  b: string;
  cases: number;
  paired: Paired;
  unpaired: Unpaired | null;
  /** The share of 1,000 simulated fair-coin runs (seed 0) at least as lopsided; null when the two never disagree. */
  coin?: number | null;
  power?: { cases: number; share: number }[] | null;
  shares?: { difference: number; low: number; high: number; cases: number } | { shown: false; reason: string; cases: number };
}

export interface Optimism {
  model: string;
  digest: string | null;
  temperature: number;
  num_predict: number;
  settings: string[];
  prompts: number;
  cases: number;
  mean_rate: number | null;
  optimism: number | null;
  shown: boolean;
  draws?: number;
}

export interface LeakRow {
  prompt: string;
  system: { case: string; part: Part }[];
  examples: { case: string; part: Part; example: number }[];
  answers: { case: string; part: Part | null }[];
}

export interface Report {
  set_id: string;
  held_out_looks: number;
  lab_looks: LabLooks;
  scorer: ScorerId;
  text_scorer: ScorerId;
  runs: RunInReport[];
  finished: { cases: number; planned: number };
  settings: FullSetting[];
  pairs: Pair[];
  optimism: Optimism[];
  prompts_tried: number;
  leaks: LeakRow[];
}

export interface ResampleStep {
  setting: string;
  draw: number;
  draws: number;
  seed: number;
  cases: string[];
  outcomes: Record<string, boolean[]>;
  shown: boolean;
  reason: "too-few" | null;
  drawn: string[] | null;
  right: number | null;
  total: number | null;
  rate: number | null;
  repeats: number | null;
}

export interface CasesNeeded {
  p1: number;
  p2: number;
  cases: number | null;
  level: number;
  power: number;
  width: { cases: number; width: number }[];
}

export type Verdict = "right" | "wrong-answer" | "no-verdict";
export interface JudgeTable { code_right: Record<Verdict, number>; code_not_right: Record<Verdict, number> }
export interface JudgeListed { judged: string; case: string | null; code: Outcome | null; verdict?: Verdict; seed: number; key: string | null; judge_reply: string | null }

export interface JudgePromptReport {
  id: string;
  inverted: boolean;
  disagreements: JudgeListed[];
  no_verdicts: JudgeListed[];
  tables: Record<string, JudgeTable>;
  agreement: { a: number; b: number; c: number; d: number; n: number; observed: number | null; expected: number | null; kappa: number | null;
    observed_rate: Rate; no_verdict: number; sample: "balanced" };
  lenient: { k: number; m: number; rate: Rate };
  self_agreement: { seeds: number[]; temperature: number | null; shown: boolean; same?: number; different?: number; no_verdict?: number; rate?: Rate };
}

export interface JudgePromptText { id: string; kind: "single" | "pair"; inverted: boolean; text: string }

export interface OrderCounts { consistent: number; first_both: number; second_both: number; wrong_both: number; no_choice: number; m: number; first_rate: Rate }

export type JudgeStatement =
  | { id: "lenient"; prompt: string; k: number; m: number }
  | { id: "self-disagreement"; prompt: string; k: number; m: number; temperature: number | null }
  | { id: "wording-not-turned"; plain: string; inverted: string; k: number; m: number }
  | { id: "first-both" | "second-both"; prompt: string; k: number; m: number }
  | { id: "order-unchanged"; prompt: string; m: number };

export interface JudgeReport {
  run: RunInReport;
  model: string | null;
  seeds: number[];
  temperature: number | null;
  chosen: { right: number; not_right: number; pairs: number; not_in_store: number; stale: number } | null;
  prompts: JudgePromptReport[];
  wording: { plain: string; inverted: string; seed: number; consistent: number; not_turned: number; m: number; rate: Rate }[];
  order: { prompt: string; seed: number | null; seeds: Record<string, OrderCounts> }[];
  statements: JudgeStatement[];
  judge_prompts: JudgePromptText[];
}

export interface JudgeSpec {
  kind: "judge";
  source_run: string;
  model: string;
  prompts?: string[];
  replies?: number;
  pairs?: number;
  seeds?: number[];
  temperature?: number;
  sample_seed?: number;
}

export interface CallView {
  run: string;
  line: Line;
  reply: string | null;
  kept: boolean;
  current: boolean;
  expected: number | string | null;
  kind: "number" | "text" | null;
}

export interface Unpaired {
  difference: number | null;
  low: number | null;
  high: number | null;
  shown: boolean;
  reason: Rate["reason"];
  excludes_zero: boolean | null;
  method: string;
}

/** The held-out check's answer: a run started (no figure, no look counted), or the figures and the new count. */
export interface HeldOutAnswer {
  setting: string;
  run: RunRecord | null;
  held_out: { setting: string; tuning: Rate; held_out: Rate; difference: Unpaired } | null;
  looks: number;
  cases: number;
  scored: number;
  seed?: number;
  /** Every answer: how often the set's held-out cases have been looked at in this lab (after this look, when it was one). */
  lab_looks?: LabLooks;
  /** A look: the cases it covered, their counts after it. */
  covered?: { cases: number; looked: number; least: number; most: number };
}

export const overviewQuery = {
  queryKey: ["evaluation", "overview"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Overview>(BASE, { signal }),
};

export function setQuery(id: string) {
  return {
    queryKey: ["evaluation", "set", id] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<CaseSet>(`${BASE}/sets/${encodeURIComponent(id)}`, { signal }),
  };
}

/** The report of a set's scoring runs under one scorer, without the simulations the score tab does not draw. */
export function reportQuery(setId: string, scorer: ScorerId) {
  return {
    queryKey: ["evaluation", "report", setId, scorer] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<Report>(`${BASE}/sets/${encodeURIComponent(setId)}/report?scorer=${scorer}&simulations=false`, { signal }),
  };
}

/**
 * The report with its resampling pictures and simulations for up to two settings in `focus`
 * (the bootstrap's 2,000 values, the paired case bootstrap, the coin runs and the power
 * curve), read for the Noise and Prompts steps.
 */
export function fullReportQuery(setId: string, focus: readonly string[] = [], scorer: ScorerId = "tolerant") {
  const params = new URLSearchParams({ scorer });
  for (const id of focus) params.append("focus", id);
  return {
    queryKey: ["evaluation", "report", setId, scorer, "full", ...focus] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<Report>(`${BASE}/sets/${encodeURIComponent(setId)}/report?${params.toString()}`, { signal }),
  };
}

export function resampleQuery(setId: string, setting: string, draw: number) {
  return {
    queryKey: ["evaluation", "resample", setId, setting, draw] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<ResampleStep>(`${BASE}/sets/${encodeURIComponent(setId)}/resample?${new URLSearchParams({ setting, draw: String(draw) })}`, { signal }),
  };
}

export function casesNeededQuery(p1: number, p2: number) {
  return {
    queryKey: ["evaluation", "cases-needed", p1, p2] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<CasesNeeded>(`${BASE}/cases-needed?${new URLSearchParams({ p1: String(p1), p2: String(p2) })}`, { signal }),
  };
}

export function judgeReportQuery(runId: string) {
  return {
    queryKey: ["evaluation", "judge", runId] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<JudgeReport>(`${BASE}/runs/${encodeURIComponent(runId)}/judge`, { signal }),
  };
}

export function runQuery(id: string) {
  return {
    queryKey: ["evaluation", "run", id] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RunView>(`${BASE}/runs/${encodeURIComponent(id)}`, { signal }),
  };
}

export function callQuery(setId: string, key: string) {
  return {
    queryKey: ["evaluation", "call", setId, key] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<CallView>(`${BASE}/sets/${encodeURIComponent(setId)}/calls/${encodeURIComponent(key)}`, { signal }),
  };
}

export const connect = () => api.post<Connection>(`${BASE}/connect`);
export const makeGarden = () => api.post<CaseSet>(`${BASE}/sets`, { from: "garden" });
export const makeGenerated = (body: { name: string; template: string; seed: number; count: number; held_out_seed?: number; held_out_count?: number }) =>
  api.post<CaseSet>(`${BASE}/sets`, { from: "generated", ...body });
export const changeSet = (set: CaseSet) => api.put<CaseSet>(`${BASE}/sets/${encodeURIComponent(set.id)}`, {
  name: set.name, cases: set.cases.map(({ id, question, expected, kind, part }) => ({ id, question, expected, kind, part })),
  prompts: set.prompts, ...(set.judge_prompts ? { judge_prompts: set.judge_prompts } : {}),
});
export const generate = (setId: string, body: { template: string; seed: number; count: number; part: Part }) =>
  api.post<CaseSet>(`${BASE}/sets/${encodeURIComponent(setId)}/generate`, body);
export const plan = (setId: string, spec: Spec | JudgeSpec, signal?: AbortSignal) => api.post<PlanSummary>(`${BASE}/plans`, { set_id: setId, spec }, { signal });
export const start = (setId: string, spec: Spec | JudgeSpec) => api.post<RunRecord>(`${BASE}/runs`, { set_id: setId, spec });
export const stop = (id: string) => api.post<RunRecord>(`${BASE}/runs/${encodeURIComponent(id)}/stop`);
export const resume = (id: string) => api.post<RunRecord>(`${BASE}/runs/${encodeURIComponent(id)}/resume`);
export const heldOut = (setId: string, setting: string, startRun: boolean) =>
  api.post<HeldOutAnswer>(`${BASE}/sets/${encodeURIComponent(setId)}/held-out`, { setting, start: startRun });

export const isGoing = (state: RunState | undefined) => state === "running" || state === "stopping";

/**
 * How often a run going is read again. The run's view holds every line so far and the
 * server works out its summary (and, for a scoring run, whether each line is still current)
 * on every read, so it is read every 2 seconds, not faster; the report is read once, when
 * the run has ended, never while it goes.
 */
export const POLL_MS = 2000;

/**
 * One run, read again every `POLL_MS` while it goes. Reading stops when the run ends, when
 * a read fails (the error is shown with a retry) and when the component goes; nothing is
 * read for no run.
 */
export function useRunPoll(id: string | null) {
  const [view, setView] = useState<RunView>();
  const [error, setError] = useState<unknown>();
  const [tick, setTick] = useState(0);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => {
    setError(undefined);
    if (!id) { setView(undefined); return; }
    const controller = new AbortController();
    let alive = true;
    const read = async () => {
      try {
        const next = await api.get<RunView>(`${BASE}/runs/${encodeURIComponent(id)}`, { signal: controller.signal });
        if (!alive) return;
        setView(next);
        if (isGoing(next.state)) timer.current = setTimeout(() => void read(), POLL_MS);
      } catch (cause) {
        if (alive && !controller.signal.aborted) setError(cause);
      }
    };
    void read();
    return () => { alive = false; controller.abort(); clearTimeout(timer.current); };
  }, [id, tick]);
  return { view: view?.id === id ? view : undefined, error, retry: () => setTick(t => t + 1) };
}
