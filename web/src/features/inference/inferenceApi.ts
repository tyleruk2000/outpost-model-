/**
 * The Inside a reply lesson's requests (`server/modellab/inference/routes.py`) and the shapes
 * of their replies, as the server's own code writes them (`jobs.py`, `store.py`,
 * `cache_lab.py`; `inferenceFixture.json` is made through those routes by
 * `server/tests/test_inference_fixture.py`).
 *
 * Opening the screen reads the setup and the saved records only: the runs' records and the
 * inference folder. A plan reads the run's settings and starts nothing. A section's job
 * starts one child process, only from the person's Measure button; the prompt's tokens come
 * from one forward pass in the server, only from the person's button.
 */
import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import type { ErrorInfo } from "../../api/types";

const BASE = "/api/inference";

export type Device = "cpu" | "mps";
/** The sections a job measures (section 1 is drawn from 3's record, 4 is part of it, 7 runs in the server). */
export type JobSection = 2 | 3 | 5 | 6 | 8 | 9;

/** One saved GPT run (`GET /setup` `runs`). */
export interface SetupRun {
  run_id: string; status: string; steps: number[]; last_step: number; private: boolean;
  dataset_id: string | null; tokeniser_id: string | null;
  n_layer: number | null; n_head: number | null; n_embd: number | null; block_size: number | null;
  /** Null when the run's tokeniser is no longer in the lab. */
  vocab_size: number | null;
  use_causal_mask: boolean;
}

export interface SectionInfo {
  /** The server's own words for defaults that depend on the model ("32, or half the context if smaller"). */
  defaults: Record<string, unknown>;
  caps: Record<string, unknown>;
  /** Repetitions after the warm-up; null for sections that repeat by seed or card. */
  repetitions: number | null;
}

export interface Kept {
  records: number; unfinished: number; bytes: number; max_records: number; max_bytes: number; max_record_bytes: number;
}

/** `GET /api/inference/setup`: reads the runs' records and the inference folder only. */
export interface Setup {
  devices: Device[]; default_device: Device; threads: number[]; default_threads: number;
  cpu_count: number | null;
  /** The 1, 5 and 15 minute load averages now, or null where the computer does not report them. */
  load_average: number[] | null;
  sections: Record<string, SectionInfo>;
  limits: { startup_seconds: number; base_seconds: number; margin: number; max_limit_seconds: number; max_prompt_characters: number };
  kept: Kept;
  /**
   * `job`: the running section's job ID and number, or null, so a page opened while it runs
   * follows it. `excluded`: the server's sentence naming other timed work that is running, or null.
   */
  busy: { section: boolean; job: { id: string; section: JobSection } | null; excluded: string | null };
  runs: SetupRun[];
  /** Section 9's Ollama row: what it would ask and its most recent job. Ollama is not asked for this. */
  ollama: {
    tags: string[]; busy: boolean; latest: { id: string; state: JobState } | null;
    defaults: { cards: number; temperature: number; num_predict: number };
    caps: { cards: number; temperature: number; num_predict: number };
    instruction: string;
  };
}

/** `POST /api/inference/ollama/look`: which of the lesson's Qwen3 tags the local Ollama has. */
export interface OllamaLook {
  address: string; version: string | null; local_only_attested: boolean; tags: string[];
  installed: { name: string; digest: string | null; size: number | null; parameter_size: string | null; quantization: string | null }[];
}

export type OllamaWay = "plain" | "schema";
export interface OllamaChecks { valid: boolean; whole: boolean; shaped: boolean; right: boolean }
export interface OllamaReply {
  content: string; cut: boolean; error: string | null; status: number | null; wall_ms: number | null;
  done_reason: string | null; eval_count: number | null; prompt_eval_count: number | null;
  eval_duration: number | null; total_duration: number | null; checks: OllamaChecks;
}
export interface OllamaCounts { replies: number; valid: number; whole: number; shaped: number; right: number }

/** The row, as `ollama_json.run_row` returns it. */
export interface OllamaRowResult {
  version: 1; made_at: string; started_at: string; seconds: number; address: string;
  ollama_version: string | null; model: string; digest: string;
  settings: { model: string; cards: number; temperature: number; num_predict: number };
  instruction: string; schema: Record<string, unknown>; example_request: Record<string, unknown>;
  replies: ({ seed: number; prompt: string; values: { name: string; count: number } } & Record<OllamaWay, OllamaReply>)[];
  tally: Record<OllamaWay, OllamaCounts>;
  conditions: { load_before: number[] | null; load_after: number[] | null; overlap: Record<string, unknown> };
}

export interface OllamaStatus {
  id: string; state: JobState; stage: string; done: number; total: number; elapsed_seconds: number;
  model: string; result?: OllamaRowResult; error?: ErrorInfo;
}

/** Asks the local Ollama which tags it has. Only call this from the person's button. */
export function lookForOllama() {
  return api.post<OllamaLook>(`${BASE}/ollama/look`, {});
}

/** Starts the row. Only call this from the person's button. */
export function askOllama(body: { model: string; cards: number; temperature: number; num_predict: number }) {
  return api.post<{ job_id: string }>(`${BASE}/ollama/jobs`, body);
}

/** The row's state; with `stop`, asks it to stop after the reply being written. */
export function ollamaStatus(id: string, stop = false, signal?: AbortSignal) {
  const url = `${BASE}/ollama/jobs/${encodeURIComponent(id)}`;
  return stop ? api.post<OllamaStatus>(`${url}/stop`, {}, { signal }) : api.get<OllamaStatus>(url, { signal });
}

/** The request a plan and a job take. */
export interface SectionBody {
  section: JobSection;
  run_id: string;
  step: number | null;
  device: Device;
  threads: number;
  /** Null: the run's held-back text. */
  text: string | null;
  confirm_private: boolean;
  settings: Record<string, unknown>;
}

/** `POST /api/inference/plan`: the settings as they will run, the limit and its work. Starts nothing. */
export interface Plan {
  section: JobSection; run_id: string; step: number; device: Device; threads: number;
  settings: Record<string, unknown>;
  limit_seconds: number;
  work: Record<string, number>;
  startup_seconds: number;
  /** A sentence when no record can be kept (the oldest named), otherwise null. Not a refusal of the plan. */
  room: string | null;
}

export type JobState = "running" | "completed" | "failed" | "cancelled";

/** `GET /api/inference/jobs/{id}`: progress is by stage, since the child reports once. */
export interface JobStatus {
  state: JobState;
  /** "opening", "reading held-back text", "measuring", "saving". */
  stage: string;
  done: number; total: number;
  elapsed_seconds: number;
  section: JobSection;
  run_id: string;
  /** Known from the "measuring" stage on. */
  limit_seconds?: number;
  record_id?: string;
  error?: ErrorInfo;
}

/** `GET /api/inference/records`: newest first. */
export interface RecordSummary {
  id: string; section: JobSection; made_at: string; run_id: string; step: number; private: boolean;
  device: Device; threads: number; disk_bytes: number;
}

/** The median, smallest, largest and count of some repetitions' times (`cache_lab.spread`). */
export interface Spread { median: number; min: number; max: number; count: number }

/** The lesson's rule on two sets of times (`cache_lab.overlap_verdict`). */
export interface Verdict { overlap: boolean; ratio: number | null; words: string | null }

export interface Machine { device: string; threads: number; cpu_count: number | null; torch: string }

/** The largest gap between two runs' scores, the step where it was, and the largest score at that step. */
export interface Gap { gap: number; step: number; largest_logit: number }

export interface Architecture {
  vocab_size: number; n_layer: number; n_head: number; n_embd: number; block_size: number;
  use_position: boolean; use_causal_mask: boolean; use_residual: boolean; use_layer_norm: boolean; use_mlp: boolean; tie_weights: boolean;
}

/** Section 2 (`cache_lab.first_and_second`). */
export interface FirstSecondRow {
  length: number; cache: boolean; warmup: boolean;
  positions: number[]; forward_ms: number[]; multiply_adds: number[]; tokens: number[];
  load_before: number[] | null; load_after: number[] | null;
}
export interface FirstSecondResult {
  machine: Machine; lengths: number[]; rows: FirstSecondRow[];
  summary: {
    by_length: {
      length: number; first_cached: Spread | null; second_cached: Spread | null; first_uncached: Spread | null; second_uncached: Spread | null;
      second_step: Verdict;
    }[];
    /** The straight line through the uncached first step's medians against the prompt length; null without two lengths. */
    fit: { fixed: number; per_position: number } | null;
  };
}

/** One step of a measured reply (`cache_lab.run_reply`). */
export interface ReplyStep {
  index: number; token: number; drawn: number; forward_ms: number; pick_ms: number;
  computed_positions: number; reused_positions: number; cache_bytes: number; multiply_adds: number;
}
export interface ReplyRepetition {
  cache: boolean; warmup: boolean; steps: ReplyStep[]; total_ms: number;
  load_before: number[] | null; load_after: number[] | null;
}
export interface CacheLayer { layer: number; key_shape: number[]; value_shape: number[]; dtype: string; bytes: number }
/** Sections 3 and 4 (`cache_lab.reply_both_ways`). */
export interface ReplyResult {
  machine: Machine;
  settings: { max_new_tokens: number; temperature: number; top_k: number | null; seed: number };
  prompt: number[];
  repetitions: ReplyRepetition[];
  same: { tokens_equal: boolean; parted_at: number | null; worst_gap: Gap; gap_by_step: number[] };
  cache: {
    positions: number; layers: CacheLayer[]; bytes: number; bytes_per_token_measured: number; bytes_per_token_formula: number;
    full_context_bytes: number; weights_bytes: number;
  };
}

/** Section 5 (`cache_lab.changed_prompt`). */
export interface ChangedResult {
  machine: Machine; original: number[]; changed: number[]; position: number; replacement: number;
  positions: { rebuild: number; reuse: number }; reused_positions: number;
  multiply_adds: { rebuild: number; reuse: number };
  repetitions: { way: "rebuild" | "reuse"; warmup: boolean; forward_ms: number; computed_positions: number; load_before: number[] | null; load_after: number[] | null }[];
  /** Layers down, positions across: the largest difference between the original and the changed prompt's stored keys (values). */
  difference: { keys: number[][]; values: number[][] };
  worst_gap: Gap;
  summary: { rebuild: Spread | null; reuse: Spread | null; comparison: Verdict };
}

/** One batch step of `batched.write_together`: counts from the shapes the loop sent. */
export interface BatchStep {
  index: number; forward_ms: number; pick_ms: number;
  computed_positions: number; key_slots: number; masked_key_slots: number; rows_finished: number;
}
export interface BatchRepetition {
  batch_size: number; warmup: boolean;
  together: {
    steps: BatchStep[]; load_before: number[] | null; load_after: number[] | null;
    total_ms: number; tokens: number; tokens_per_second: number; first_token_ms: number[]; step_wait_ms: number[];
  };
  alone: {
    replies: { forward_ms: number[]; pick_ms: number[] }[]; load_before: number[] | null; load_after: number[] | null;
    total_ms: number; tokens: number; tokens_per_second: number; first_token_ms: number[];
  };
}
/** Per reply over the kept repetitions (`batched._per_reply`). */
export interface PerReply { median: number[]; min: number[]; max: number[] }
export interface PaddingShares {
  prefill: { pad_positions: number; positions: number; share: number };
  decode: { masked_key_slots: number; key_slots: number; share: number };
  endings: { row_steps_after_end: number; row_steps: number; share: number };
}
export interface BatchSize {
  batch_size: number; prompt_lengths: number[]; reply_lengths: number[];
  together: { tokens_per_second: Spread | null; total_ms: Spread | null; first_token_ms: PerReply; step_wait_ms: Spread | null };
  alone: { tokens_per_second: Spread | null; total_ms: Spread | null; first_token_ms: PerReply };
  /** Alone over together, by the lesson's rule (`cache_lab.overlap_verdict`). */
  comparison: Verdict;
  padding: PaddingShares;
  same: { tokens_equal: boolean; parted_at: number | null; worst_gap: Gap; worst_gap_by_reply: number[] };
}
/** Section 6 (`batched.batching`). */
export interface BatchingResult {
  machine: Machine;
  settings: { batch_sizes: number[]; prompt_length: number; reply_length: number; uneven_prompts: boolean; uneven_replies: boolean; repetitions: number };
  repetitions: BatchRepetition[];
  summary: { by_batch_size: BatchSize[] };
}

/** One setting of section 8 (and of section 7's columns): `top_k` null is off, `top_p` 1 keeps every token. */
export interface SamplingSetting { temperature: number; top_k: number | null; top_p: number }
export interface SeedReply { seed: number; tokens: number[]; log_probabilities: number[]; forward_ms: number; pick_ms: number }
/** Section 8 (`sampling_lab.seed_sweep`). */
export interface SeedsResult {
  machine: Machine; prompt: number[]; seeds: number; max_new_tokens: number;
  by_setting: {
    settings: SamplingSetting; replies: SeedReply[]; load_before: number[] | null; load_after: number[] | null;
    summary: {
      distinct_replies: number | null; distinct_2: number | null;
      repeated_4gram_share: Spread | null; mean_surprise_bits: Spread | null; first_difference: number | null;
    };
  }[];
}

export interface Listed { id: number; text: string; prob: number }
/** One forced step (`constrained.forced_reply`). */
export interface ForcedStep {
  index: number; token: number; text: string; state: string; vocab_size: number;
  allowed_count: number; budget_removed: number; forced: boolean;
  /** The model's own probability (temperature 1, no cuts) on the allowed tokens, and on the rest. */
  allowed_share: number; removed_share: number;
  /** The five likeliest by the model's own probability, before the mask. */
  wanted: Listed[];
  /** The five likeliest allowed, after the mask and the settings, with the model's own probability. */
  allowed_top: (Listed & { model_prob: number })[];
  forward_ms: number; mask_ms: number; first_visit_ms: number; pick_ms: number;
}
export interface Checks { valid: boolean; shaped: boolean; right: boolean | null }
export interface ForcedReply {
  seed: number;
  forced: { tokens: number[]; text: string; steps: ForcedStep[]; complete: boolean; cut_off: boolean; stopped: string; wall_ms: number };
  free: { tokens: number[]; text: string; steps: { index: number; token: number; forward_ms: number; pick_ms: number }[]; wall_ms: number };
  load_before: number[] | null; load_between: number[] | null; load_after: number[] | null;
  checks: { forced: Checks; free: Checks };
}
export interface Counts { valid: number; shaped: number; right: number | null }
/** Section 9 (`worker.py` with `constrained.py`, tallied by `jobs._tally`). */
export interface ForcedResult {
  machine: Machine;
  feasibility: { feasible: boolean; fewest_tokens: number | null; stuck_after: string | null; missing: string | null; message: string | null };
  preparation_ms: number;
  replies: ForcedReply[];
  /** Null when nothing was written (the shape cannot be written in these tokens). */
  tally: { replies: number; free: Counts; forced: Counts & { cut_off: number } } | null;
  summary?: Record<"forced_forward_ms" | "forced_mask_ms" | "forced_pick_ms" | "free_forward_ms" | "free_pick_ms", Spread | null>;
}
/** Section 9's prompt as kept: the record cards with their values, or the typed prompt. */
export interface CardsPrompt {
  source: "record cards" | "typed";
  cards?: { prompt: string; values: Record<string, unknown>; ids: number[]; unknown_positions: number[] }[];
  ids?: number[];
  unknown_positions?: number[];
}

export interface Conditions {
  load_before: number[] | null; load_after: number[] | null; cpu_count: number | null;
  python: string; torch: string; machine: string; platform: string;
  overlap: { training: boolean; knowledge: boolean };
}

/** `GET /api/inference/records/{id}`: one whole `record.json` (version 1). */
export interface InferenceRecord<R = unknown> {
  version: 1; id: string; section: JobSection; made_at: string; started_at: string;
  run: { run_id: string; step: number; private: boolean; architecture: Architecture; parameters: number; dataset_id: string | null; tokeniser_id: string | null };
  device: Device; threads: number;
  settings: Record<string, unknown>;
  prompt: { source: "held-back text" | "typed" | "record cards"; ids?: number[] };
  /** Repetitions after the warm-up; null for sections 8 and 9. */
  repetitions: number | null;
  warmup: boolean;
  conditions: Conditions;
  limit: { seconds: number; work: Record<string, number>; base_seconds: number; margin: number; startup_seconds: number };
  child: Record<string, unknown>;
  inputs: Record<string, unknown>;
  /** One sentence per measure, in the server's words. */
  meanings: Record<string, string>;
  result: R;
}

/** `POST /api/inference/distribution`: one forward pass in the server on the CPU. */
export interface Distribution {
  run_id: string; step: number; private: boolean; vocab_size: number;
  prompt: { source: "typed" | "held-back text"; ids: number[]; texts: string[] };
  token_texts: string[];
  logits: number[];
  dtype: "float32"; device: "cpu";
}

export const setupQuery = {
  queryKey: ["inference", "setup"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Setup>(`${BASE}/setup`, { signal }),
};

export function recordsQuery(runId: string, step: number) {
  return {
    queryKey: ["inference", "records", runId, step] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<RecordSummary[]>(`${BASE}/records?run_id=${encodeURIComponent(runId)}&step=${step}`, { signal }),
  };
}

export function recordQuery<R>(id: string, confirmPrivate: boolean) {
  return {
    queryKey: ["inference", "record", id, confirmPrivate] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<InferenceRecord<R>>(recordPath(id, confirmPrivate), { signal }),
    staleTime: Infinity,
  };
}

/** The address of a saved record's JSON, as the server keeps it. */
export function recordPath(id: string, confirmPrivate: boolean): string {
  return `${BASE}/records/${encodeURIComponent(id)}${confirmPrivate ? "?confirm_private=true" : ""}`;
}

/** A plan of the section with these settings; refused in the server's words when it cannot run. */
export function planQuery(body: SectionBody) {
  return {
    queryKey: ["inference", "plan", body] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.post<Plan>(`${BASE}/plan`, body, { signal }),
    retry: false,
  };
}

/** The run's own model's tokens at that step, in id order (`GET /api/runs/{id}/vocab`): reads the tokeniser only. */
export function vocabQuery(runId: string, step: number) {
  return {
    queryKey: ["inference", "vocab", runId, step] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<{ id: number; text: string }[]>(`/api/runs/${encodeURIComponent(runId)}/vocab?step=${step}`, { signal }),
    staleTime: Infinity, retry: false,
  };
}

/** One forward pass in the server. Only call this from the person's button. */
export function readDistribution(body: { run_id: string; step: number | null; text: string | null; confirm_private: boolean }, signal?: AbortSignal) {
  const { text, ...rest } = body;
  return api.post<Distribution>(`${BASE}/distribution`, text === null ? rest : body, { signal });
}

/** How often a running section's status is read. */
export const POLL_MS = 500;

/**
 * One section's job: start it, read its status every `POLL_MS` until it ends, stop it. Reading
 * stops when the job ends, when a read fails, and when the screen goes (unmount). `onDone` gets
 * the saved record's ID.
 */
export function useSectionJob(onDone: (status: JobStatus) => void) {
  const [status, setStatus] = useState<JobStatus>();
  const [error, setError] = useState<unknown>();
  const [starting, setStarting] = useState(false);
  const [section, setSection] = useState<JobSection | null>(null);
  const work = useRef<AbortController | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const jobId = useRef("");
  const seen = useRef(new Set<string>());
  const done = useRef(onDone);
  useEffect(() => { done.current = onDone; });
  useEffect(() => () => { work.current?.abort(); clearTimeout(timer.current); }, []);

  async function read(stop: boolean) {
    const controller = work.current;
    if (!controller || controller.signal.aborted || !jobId.current) return;
    clearTimeout(timer.current);
    const url = `${BASE}/jobs/${encodeURIComponent(jobId.current)}`;
    try {
      const next = stop ? await api.post<JobStatus>(`${url}/stop`, {}, { signal: controller.signal })
        : await api.get<JobStatus>(url, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setStatus(next);
      if (next.state === "running") timer.current = setTimeout(() => void read(false), POLL_MS);
      else { jobId.current = ""; done.current(next); }
    } catch (cause) {
      if (controller.signal.aborted) return;
      jobId.current = "";
      setError(cause);
    }
  }

  /**
   * Follow a section that is already running (the setup's `busy.job`): this page was opened,
   * or opened again, while it ran. A job this hook has started or followed is not followed again.
   */
  function follow(id: string, followed: JobSection) {
    if (starting || jobId.current || seen.current.has(id)) return;
    seen.current.add(id);
    work.current?.abort();
    clearTimeout(timer.current);
    work.current = new AbortController();
    setStatus(undefined); setError(undefined); setSection(followed);
    jobId.current = id;
    void read(false);
  }

  async function start(body: SectionBody) {
    if (starting || jobId.current) return;
    work.current?.abort();
    clearTimeout(timer.current);
    const controller = new AbortController();
    work.current = controller;
    setStarting(true); setStatus(undefined); setError(undefined); setSection(body.section);
    try {
      const { job_id } = await api.post<{ job_id: string }>(`${BASE}/jobs`, body, { signal: controller.signal });
      if (controller.signal.aborted) return;
      jobId.current = job_id;
      seen.current.add(job_id);
      await read(false);
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause);
    } finally {
      if (work.current === controller) setStarting(false);
    }
  }

  const running = starting || status?.state === "running";
  return { status, error, starting, running, section, start, follow, stop: () => void read(true) };
}

/** A job's failure as an error the shared error view shows: the server's words. */
export function jobError(status: JobStatus): ApiError | null {
  return status.error ? new ApiError({ status: 409, ...status.error }) : null;
}
