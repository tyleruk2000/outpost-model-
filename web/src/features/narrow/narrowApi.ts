/**
 * The narrow-model lesson's requests (`server/modellab/narrow/routes.py`) and the shapes of their
 * replies, as the server's own code writes them (`jobs.py`, `scoring.py`, `evaluate.py`).
 * `narrowFixture.json` is made through those routes (`server/tests/test_narrow_fixture.py`) and only
 * tests import it. Nothing here connects outside the lab.
 *
 * Polling: a run is read again while it trains, and never after an error, an end or the screen
 * closing (react-query stops a query's timer when nothing shows it).
 */
import { queryOptions } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { Paired, Rate } from "../../components/passRateStats";
const BASE = "/api/narrow";
export const POLL_MS = 1500;

export type Kind = "drop" | "double" | "swap" | "near_key" | "first_key" | "any_letter" | "two";
export interface Load { load_1m: number | null; cores: number | null }
export interface Candidate { name: string; steps: number; batch_size?: number }
/** A removal from the known-words split: its count, and only the pairs near a development slip (none near an authored one). */
/** Lines left out because their typed word is a word of a query the test scores (lab-jr5): counts only. */
export interface Withheld { lines: number; words: number }
/** Which training lines a run was trained on: today's, those of 28 December 2026, others, or none named. */
export type LinesFrom = "now" | "before" | "other" | null;
export interface Removal { reason: string; count: number; pairs: { removed: string; protected: string; edits: number }[] }

export interface Overview {
  word_list: { source: string; passages: number; words: number; offerable: number; rare: number; sha256: string };
  split: { test: number; dev: number; train: number; sha256: string; pinned: string[]; test_words_with_another_form_in_training: number };
  kinds: { kind: Kind; name: string; lines: number; dropped: number }[];
  lines: {
    new: { lines: number; kinds: Record<string, number>; sha256: string; withheld: Withheld };
    known: { lines: number; kinds: Record<string, number>; removals: Removal[]; closest: { kept: string; protected: string; edits: number }[]; sha256: string; withheld: Withheld } | { error: string };
  };
  first_rows: { word: string; kind: Kind; slip: string; line: string }[];
  dev_cases: number;
  candidates: Candidate[];
  choosing_rule: string;
  frozen: { candidate: Candidate } | null;
  authored: { present: false } | {
    present: true; sha256: string; written_by: string; checked_by: string; written_on: string;
    parts: Record<string, number>; kinds: Record<string, number>; outside: Record<string, number>;
    ceiling: { slips: number; beyond_limit: number; another_as_near: number } | null;
  };
  looks: { readable: true; authored: LookSummary; completion: LookSummary } | { readable: false; error: LabError };
  limits: { max_steps: number; max_seeds: number; max_runs: number; seed_seconds: number; max_words: number; max_typed: number; weights_bytes: number };
  busy: { id: string; kind: "training" | "scoring" } | null;
}

export interface LookSummary { cases: number; looked: number; least: number; most: number }
export interface LabError { code: string; message: string; hint?: string | null }

export interface DevCase { id: string; slip: string; word: string; kind: Kind; offers: Record<string, string | null> }
export interface Baselines { cases: DevCase[]; arms: Record<string, Rate>; by_kind: Record<string, Record<Kind, { k: number; n: number }>> }

export interface CurvePoint { step: number; loss: number | null; seconds: number; dev_held?: number; dev_free?: number; dev_n?: number }
export interface Seed {
  seed: number; curve: CurvePoint[]; seconds: number; steps_done: number; ended: string; threads: number;
  parameters: number; weight_bytes: number; weights_bytes?: number; load_before: Load; load_after: Load;
  peak_memory_bytes: number | null; finished: string;
}

export interface ArmScore {
  slips: Rate; generator: Rate; outside: Rate; by_kind: Record<string, Rate>;
  said: { "right word": number; "another word": number; nothing: number };
  over_words: [number, number] | null; clean_rare: Rate;
  nonsense: { rate: Rate; triggered: number; by_construction: number };
  clean_offerable: { n: number; offered: number }; real_word: { n: number; offered: number };
}
export type Against = Paired & { over_words: [number, number, number] | null };
export interface Verdict {
  arms: string[]; verdicts: string[]; development_margins: number[];
  conclusion: "better" | "worse" | "not shown"; primary: boolean;
  median_seed?: number; range?: [number, number]; note?: string;
}
export interface CompletionArm { at_1: Rate; at_3: Rate; letters_saved: { mean: number | null; min: number | null; max: number | null; words_never_first: number } }
export interface OutpostSlip { query: string; slip: string; meant: string; source: string; meant_listed: number; triggers: boolean; offers: Record<string, string | null> }
export interface Timing { threads: number; load_before: Load; load_after: Load; cases: number; warm_up: number; arms: Record<string, { median_ms: number; min_ms: number; max_ms: number; n: number }> }

export interface TestResult {
  scores: Record<string, ArmScore>; against_rule: Record<string, Against>; verdicts: Record<string, Verdict>;
  right_beyond_limit: Record<string, number>;
  completion: { cases: number; words: number; arms: Record<string, CompletionArm> };
  outpost_slips: OutpostSlip[]; looks_before: LookSummary; looks_after: LookSummary; read: number; timing: Timing;
}

export interface Dev { arms: Record<string, Rate>; by_kind: Record<string, Record<Kind, { k: number; n: number }>>; cases: DevCase[]; rights: Record<string, number> }

export type RunState = "queued" | "training" | "stopping" | "complete" | "stopped" | "failed" | "left_running";
export interface RunRecord {
  id: string; created: string; candidate: string; steps_changed: boolean; settings: Record<string, number | string>;
  seeds: number[]; splits: ("new" | "known")[]; state: RunState; error: LabError | null;
  trained: Record<string, Seed>; stopped: Record<string, Seed>;
  conditions: { threads: number; load_start: Load; load_end: Load | null; others: string[] };
  progress: { state?: string; split?: string; seed?: number; step?: number; steps?: number; done?: number; of?: number; curve?: CurvePoint[] } | null;
  dev: Dev | null; test: TestResult | null; test_reads: { at: string; reason?: string; cases: number }[];
  lines_from?: LinesFrom;
}
export interface RunListed { id: string; created?: string; candidate?: string; state?: RunState; seeds?: number[]; splits?: string[]; trained?: string[]; test_reads?: number; damaged?: boolean; error?: LabError | null; lines_from?: LinesFrom }
export interface Answer { word: string; triggers: boolean; count: number; offers: Record<string, string | null>; beams: Record<string, [string, number][]> }

export const narrowKey = ["narrow"] as const;
export const going = (state: RunState | undefined) => state === "queued" || state === "training" || state === "stopping";

export const overviewQuery = queryOptions({
  queryKey: [...narrowKey, "overview"],
  queryFn: ({ signal }) => api.get<Overview>(BASE, { signal }),
});
export const baselinesQuery = queryOptions({
  queryKey: [...narrowKey, "baselines"],
  queryFn: ({ signal }) => api.get<Baselines>(`${BASE}/baselines`, { signal }),
});
export const runsQuery = queryOptions({
  queryKey: [...narrowKey, "runs"],
  queryFn: ({ signal }) => api.get<RunListed[]>(`${BASE}/runs`, { signal }),
});
export const runQuery = (id: string) => queryOptions({
  queryKey: [...narrowKey, "run", id],
  queryFn: ({ signal }) => api.get<RunRecord>(`${BASE}/runs/${encodeURIComponent(id)}`, { signal }),
  refetchInterval: ({ state }) => state.status !== "error" && going(state.data?.state) ? POLL_MS : false,
});

export interface RunBody { candidate?: string; steps?: number; seeds?: number; splits?: ("new" | "known")[] }
export const startRun = (body: RunBody) => api.post<RunRecord>(`${BASE}/runs`, body);
export const stopRun = (id: string) => api.post<RunRecord>(`${BASE}/runs/${encodeURIComponent(id)}/stop`, {});
export const scoreRun = (id: string, body: { part: "dev" | "test"; reason?: string }) =>
  api.post<RunRecord>(`${BASE}/runs/${encodeURIComponent(id)}/score`, body);
export const answerWord = (id: string, word: string) => api.post<Answer>(`${BASE}/runs/${encodeURIComponent(id)}/answer`, { word });

// ---- The prompted local model, on the development slips only (server/modellab/narrow/reference.py) ----

export type RefSaid = "right word" | "another word" | "nothing" | "unreadable";
export interface Spread { median: number; min: number; max: number; n: number }
export interface RefRow {
  id: string; slip: string; word: string; kind: Kind; said: RefSaid; said_text: string; offer: string | null; readable: boolean;
  wall_ms: number; ollama_ms: number | null; load_ms: number | null; eval_count: number | null;
}
export interface RefSummary {
  n: number; rate: Rate; rule: Rate; against_rule: Paired; said: Record<RefSaid, number>; not_offerable: number; unchanged: number;
  by_kind: Record<Kind, { k: number; n: number }>; wall_ms: Spread | null; ollama_ms: Spread | null; within_wait: number; ollama_within_wait: number;
}
export interface RefSettings { prompt_sha256: string; temperature: number; seed: number; num_predict: number; think: boolean; format: string; cases: number; warm_up: number; given_word_list: boolean }
export interface RefConditions {
  digest: string | null; size: number | null; parameter_size: string | null; quantization: string | null; ollama_version: string | null;
  address: string; load_start: Load; load_end: Load | null;
}
export interface RefMeasurement {
  model: string; state: "running" | "complete" | "stopped" | "failed"; error: LabError | null; started: string; ended: string | null;
  of: number; done: number; settings: RefSettings; conditions: RefConditions; rows: RefRow[]; summary: RefSummary | null;
}
export interface RefListed { at: string; address: string; version: string | null; local_only_attested: boolean; installed: string[]; usable: { name: string; parameter_size: string | null; quantization: string | null; size: number | null }[] }
export interface ReferenceView {
  models: string[]; prompt: string; prompt_sha256: string; cases: number; warm_up: number; outpost_wait_ms: number;
  local_only_attested: boolean; address: string; listed: RefListed | null; running: RefMeasurement | null; latest: Record<string, RefMeasurement>;
}

export const referenceQuery = queryOptions({
  queryKey: [...narrowKey, "reference"],
  queryFn: ({ signal }) => api.get<ReferenceView>(`${BASE}/reference`, { signal }),
  refetchInterval: ({ state }) => state.status !== "error" && state.data?.running ? POLL_MS : false,
});
export const connectReference = () => api.post<ReferenceView>(`${BASE}/reference/connect`, {});
export const startReference = (model: string) => api.post<ReferenceView>(`${BASE}/reference/runs`, { model });
export const stopReference = () => api.post<ReferenceView>(`${BASE}/reference/stop`, {});
