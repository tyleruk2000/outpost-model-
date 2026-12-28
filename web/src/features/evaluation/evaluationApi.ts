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
  kind: "score";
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

export interface Report {
  set_id: string;
  held_out_looks: number;
  scorer: ScorerId;
  text_scorer: ScorerId;
  runs: RunInReport[];
  finished: { cases: number; planned: number };
  settings: SettingReport[];
  pairs: { a: string; b: string; cases: number; paired: Paired }[];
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
export const plan = (setId: string, spec: Spec, signal?: AbortSignal) => api.post<PlanSummary>(`${BASE}/plans`, { set_id: setId, spec }, { signal });
export const start = (setId: string, spec: Spec) => api.post<RunRecord>(`${BASE}/runs`, { set_id: setId, spec });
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
