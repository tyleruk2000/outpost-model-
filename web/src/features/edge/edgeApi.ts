/**
 * The speed, size and quality lesson's calls (lab-4gh.9): those that are the person's own
 * actions (phase 3), and the screen's reads of `/api/edge` and the bench job (phase 4).
 *
 * - Opening the screen reads the overview and the saved benches: the runs' records and the
 *   edge folder only. Nothing starts and nothing is contacted until a button is pressed.
 * - `listOllamaModels`: the local Ollama's models through the Agents lab's Connect, only
 *   from the person's button.
 * - `timeOllamaReply`: one reply timed in the local Ollama (`POST /api/edge/ollama-reference`),
 *   sent only from the person's button. The server makes the calls; this page never
 *   contacts Ollama.
 * - `timeChatReplyThroughLab`: one Chat reply through the lab's own route, timed on the
 *   browser's clock from just before sending to the first token's event, beside the
 *   server's own figures for the same reply. Both clocks are on this computer, over the
 *   loopback; the difference is the lab's HTTP, the server's work before its clock starts,
 *   and the browser reading the stream, not a network between two places.
 */

import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import type { ChatMeasurement, ChatRequest, ErrorInfo } from "../../api/types";
import type { Connection } from "../agents";
import { chat } from "../chat/index.send";

/** At most this many new tokens, greedy, as the bench makes (`edge/bench.py` MAX_NEW_TOKENS). */
export const NEW_TOKENS = 64;

/** `POST /api/edge/ollama-reference`: what Ollama reported for one reply, and the lab's own clock. */
export interface OllamaReferenceReply {
  version: 1;
  made_at: string;
  address: string;
  model: string;
  /** The exact chat request the server sent, parsed. */
  request: Record<string, unknown>;
  capabilities: string[];
  /** From `/api/show`, as Ollama reports them. */
  details: { family: string | null; format: string | null; parameter_size: string | null; quantization_level: string | null };
  /**
   * Whether `/api/ps` listed the model before the reply. Not whether the reply loaded it: Ollama
   * loads a model again when it was loaded with other options (another lab's context size), which
   * `metrics.load_duration` shows.
   */
  loaded_before: boolean;
  /** `/api/ps` for this model before and after the reply, in bytes as Ollama reports them; null when not listed. */
  memory_before: OllamaMemory | null;
  memory_after: OllamaMemory | null;
  /** Ollama's own counts, and durations in nanoseconds; null where it gave no whole number. */
  metrics: {
    prompt_eval_count: number | null; eval_count: number | null; total_duration: number | null;
    load_duration: number | null; prompt_eval_duration: number | null; eval_duration: number | null;
  };
  done_reason: string | null;
  reply: { content: string; thinking: string };
  /**
   * The lab server's own clock from just before it connects to send the chat to Ollama: the reply
   * body's first bytes, the first line with text, and the last byte.
   */
  lab_clock: { first_byte_ms: number | null; first_token_ms: number | null; total_ms: number };
  conditions: {
    load_before: number[] | null; load_after: number[] | null; platform: string; machine: string; cpu_count: number | null;
    overlap: Record<"before" | "after", { training: boolean; knowledge: boolean; tree: boolean }>;
  };
}

export interface OllamaMemory {
  size: number | null;
  size_vram: number | null;
  context_length: number | null;
}

/** Time one reply in the local Ollama. Only call this from the person's button. */
export function timeOllamaReply(model: string, prompt: string, signal?: AbortSignal): Promise<OllamaReferenceReply> {
  return api.post<OllamaReferenceReply>("/api/edge/ollama-reference", { model, prompt }, { signal });
}

/** Ollama's later tokens per second, worked out from its own `eval_count` and `eval_duration`; null without both. */
export function ollamaTokensPerSecond(metrics: OllamaReferenceReply["metrics"]): number | null {
  const { eval_count: count, eval_duration: nanoseconds } = metrics;
  return count !== null && nanoseconds !== null && nanoseconds > 0 ? count / (nanoseconds / 1e9) : null;
}

export interface LoopbackChoice {
  runId: string;
  step: number | null;
  text: string;
  confirmPrivate?: boolean;
}

export interface LoopbackTiming {
  /** Browser's clock: from just before sending to the first token's event; null if no token came. */
  browser_first_token_ms: number | null;
  /** Browser's clock: from just before sending to the stream's last event. */
  browser_total_ms: number;
  /** The server's measurement of the same reply (Chat's **Measure native inference**), or null if it sent none. */
  server: ChatMeasurement | null;
  /**
   * The browser's first token less the server's `time_to_first_token_ms`: the time outside the
   * server's own clock (HTTP over the loopback, the server's work before its clock starts, and
   * the browser reading the event). Worked out from two measurements; null without both.
   */
  outside_server_ms: number | null;
  text: string;
  stop_reason: "newline" | "token_limit" | null;
}

/** The Chat request the loopback row sends: greedy, `NEW_TOKENS` at most, measured on the server. */
export function loopbackRequest({ runId, step, text, confirmPrivate }: LoopbackChoice): ChatRequest {
  return {
    run_id: runId, step, messages: [{ role: "you", text }], temperature: 0, seed: 0, max_new_tokens: NEW_TOKENS,
    measure_inference: true, ...(confirmPrivate ? { confirm_private: true } : {}),
  };
}

/** Send one Chat reply and time it on the browser's clock beside the server's own figures. */
export async function timeChatReplyThroughLab(
  choice: LoopbackChoice,
  { signal, clock = () => performance.now() }: { signal?: AbortSignal; clock?: () => number } = {},
): Promise<LoopbackTiming> {
  const seen: { firstToken: number | null; measurement: ChatMeasurement | null } = { firstToken: null, measurement: null };
  const started = clock();
  const done = await chat(loopbackRequest(choice), {
    onPrompt: (_prompt, _ids, _context, _generation, sent) => {
      if (sent) seen.measurement = sent;
    },
    onStep: step => {
      if (seen.firstToken === null) seen.firstToken = clock() - started;
      if (step.measurement) seen.measurement = step.measurement;
    },
  }, signal);
  const total = clock() - started;
  if (!done) throw new ApiError({
    status: 200, code: "generation_failed", message: "The reply ended before the server finished it.",
    hint: "Try again. If it happens again, the lab’s log in the terminal has the details.",
  });
  const { firstToken } = seen;
  const server = done.measurement ?? seen.measurement;
  const serverFirst = server?.time_to_first_token_ms ?? null;
  return {
    browser_first_token_ms: firstToken,
    browser_total_ms: total,
    server,
    outside_server_ms: firstToken !== null && serverFirst !== null ? firstToken - serverFirst : null,
    text: done.text,
    stop_reason: done.stop_reason ?? null,
  };
}

// ---------------------------------------------------------------- the screen's reads (phase 4)

export type VariantId = "f32" | "f16" | "bf16" | "int8-storage" | "int4-storage" | "int8-dynamic";
export type Device = "cpu" | "mps";

/** One saved GPT run the bench can take (`GET /api/edge/overview` `runs`). */
export interface EdgeRunRow {
  run_id: string; status: string; steps: number[]; last_step: number; private: boolean;
  dataset_id: string | null; tokeniser_id: string | null;
  n_layer: number | null; n_head: number | null; n_embd: number | null; block_size: number | null;
  /** Null when the run's tokeniser is no longer in the lab. */
  vocab_size: number | null; f32_bytes: number | null;
}

export interface VariantInfo {
  id: VariantId; label: string; stores: string; computes_in: string; deprecated: boolean;
  available: boolean; reason: string | null;
}

export interface Kept { benches: number; unfinished: number; bytes: number; max_benches: number; max_bytes: number }

/** `GET /api/edge/overview`: reads the runs' records and the edge folder only; starts and contacts nothing. */
export interface EdgeOverview {
  devices: Device[]; default_device: Device; threads: number[]; default_threads: number; cpu_count: number | null;
  engines: { supported: string[]; chosen: string | null };
  variants: VariantInfo[];
  limits: {
    max_runs: number; max_new_tokens: number; max_prompt_characters: number; repetitions: number; warm_replies: number;
    max_weight_bytes: number; max_benches: number; max_bytes: number; startup_seconds: number;
    quality_max_seconds: number; timing_max_seconds: number;
  };
  kept: Kept;
  busy: { bench: boolean; excluded: string | null };
  runs: EdgeRunRow[];
}

export type PlanFile = { id: VariantId; available: true; worked_out_bytes: number | null; at_most_bytes: number }
  | { id: VariantId; available: false; reason: string };

/** `GET /api/edge/plan`: the disk a bench would write, worked out from the shapes before Start. */
export interface EdgePlan {
  runs: { run_id: string; files: PlanFile[] }[];
  at_most_bytes: number; kept: Kept; free_disk_bytes: number; disk_reserve_bytes: number;
  fits: boolean; reason: string | null;
}

export interface EdgeJob {
  state: "running" | "completed" | "failed" | "cancelled"; stage: string; done: number; total: number;
  elapsed_seconds: number; error?: ErrorInfo; bench_id?: string;
}

export interface BenchSummary {
  id: string; made_at: string; runs: { run_id: string; step: number; private: boolean }[]; device: Device; disk_bytes: number;
}

export interface Overlap { training: boolean; knowledge: boolean }

export interface WarmReply {
  first_token_ms: number; tokens: number; later_tokens_ms: number; later_tokens_per_second: number | null; cpu_ms: number;
}

/** One new process of the ladder (`edge/bench.py` `_repetition`), every time in milliseconds. */
export interface Repetition {
  repetition: number; file_read_ms: number; new_process_ms: number; bytes_received_ms: number; model_built_ms: number;
  first_token_ms: number; rebuilt_ms: number; first_token_again_ms: number; rebuild_and_first_token_ms: number;
  loaded_process_ms: { value: number; sum_of: string[]; label: string };
  cpu_ms: Record<string, number>; marks: Record<string, number>; warm: WarmReply[];
  memory: {
    rss_after_imports_bytes: number | null; rss_after_receiving_bytes: number | null; rss_after_build_bytes: number | null;
    model_added_bytes: number | null; max_rss: { ru_maxrss: number; unit: "bytes" | "KiB"; bytes: number };
    mps: Record<string, number | null> | null;
  };
  threads: number; load_before: number[] | null; load_after: number[] | null;
  overlap: { before: Overlap; after: Overlap };
}

export interface Timing {
  device: Device; unavailable?: string; code?: string; work_limit_seconds?: number;
  repetitions?: Repetition[];
  /** The request exactly as each repetition's child received it; absent from a bench made before it was kept. */
  request?: Record<string, unknown>;
}

export interface BenchVariant {
  id: VariantId; label: string; stores: string; computes_in: string; deprecated: boolean;
  worked_out_bytes: number | null; available: boolean; reason?: string;
  file?: string; file_bytes?: number; at_most_bytes?: number; engine?: string | null; note?: string | null;
  timing?: Timing;
}

export interface QualityRow {
  held_back_loss?: number; top_token_agreement?: number; agreeing?: number; positions?: number;
  max_score_difference?: number; greedy_ids?: number[]; first_difference?: number | null; chunked?: boolean;
  seconds?: number; cpu_seconds?: number; threads?: number; shared_loss?: number;
  work_limit_seconds?: number; started_to_ready_ms?: number;
  unavailable?: string; code?: string;
  /** The request exactly as the quality child received it; absent from a bench made before it was kept. */
  request?: Record<string, unknown>;
}

export interface RecordedCheck {
  recorded_validation_loss: number | null; evaluated_on: string | null; reason?: string;
  difference?: number; tolerance?: number; tolerance_basis?: string; environment_matches?: boolean | null; within?: boolean;
}

export interface MeasuredQuality {
  windows: { batches: number; batch_size: number; context: number; seed: number };
  variants: Partial<Record<VariantId, QualityRow>>;
  recorded_check: RecordedCheck | null;
}
export type RunQuality = { unavailable: string } | MeasuredQuality;

export interface BenchRun {
  run_id: string; step: number; private: boolean; architecture: Record<string, number | boolean>;
  parameters: number; dataset_id: string; tokeniser_id: string; original_kind: "checkpoint" | "snapshot";
  original_file_bytes: number;
  variants: { id: VariantId; file?: string; file_bytes?: number; worked_out_bytes: number | null; at_most_bytes?: number }[];
}

/** `GET /api/edge/benches/{id}`: the whole saved `bench.json` (version 1). */
export interface Bench {
  version: 1; id: string; made_at: string; runs: BenchRun[];
  settings: {
    device: Device; threads: number; prompt_ids: number[]; prompt_source: "typed" | "held-back text";
    max_new_tokens: number; temperature: number; evaluation_batches: number; quality_device: string;
    repetitions: number; warm_replies: number;
  };
  conditions: {
    load_before: number[] | null; load_after: number[] | null; python: string; torch: string; machine: string;
    platform: string; engine: string | null; cpu_count: number | null; overlap: Overlap;
  };
  variants: BenchVariant[];
  planned_bytes: number;
  quality: Record<string, RunQuality>;
  size_comparison: null | {
    windows: { batches: number; batch_size: number; context: number; from: string; label: string };
    runs: { run_id: string; parameters: number; file_bytes: number | null; own_windows_loss: number | null; shared_windows_loss: number | null }[];
  };
}

export interface VocabToken { id: number; text: string }

export const overviewQuery = {
  queryKey: ["edge", "overview"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<EdgeOverview>("/api/edge/overview", { signal }),
};
export function planQuery(runIds: string[]) {
  const query = runIds.map(id => `run_ids=${encodeURIComponent(id)}`).join("&");
  return {
    queryKey: ["edge", "plan", ...runIds] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<EdgePlan>(`/api/edge/plan?${query}`, { signal }),
    retry: false,
  };
}
export const benchesQuery = {
  queryKey: ["edge", "benches"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<BenchSummary[]>("/api/edge/benches", { signal }),
};
export function benchQuery(id: string, confirmPrivate: boolean) {
  return {
    queryKey: ["edge", "bench", id, confirmPrivate] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<Bench>(`/api/edge/benches/${encodeURIComponent(id)}${confirmPrivate ? "?confirm_private=true" : ""}`, { signal }),
    staleTime: Infinity,
  };
}
/** The run's own model's tokens at that step, in id order, to show a greedy reply's ids as text. */
export function vocabQuery(runId: string, step: number) {
  return {
    queryKey: ["edge", "vocab", runId, step] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<VocabToken[]>(`/api/runs/${encodeURIComponent(runId)}/vocab?step=${step}`, { signal }),
    staleTime: Infinity, retry: false,
  };
}

/** The local Ollama's installed models, through the Agents lab's Connect. Only from the person's button. */
export const listOllamaModels = () => api.post<Connection>("/api/agents/connect", {});

export interface StartBench {
  run_ids: string[]; step: number | null; device: Device; threads: number; prompt: string | null; confirm_private: boolean;
}

/** Start a bench, follow it every 500 ms, and stop it on request. */
export function useBenchJob(onDone: (benchId: string) => void) {
  const [status, setStatus] = useState<EdgeJob>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [jobId, setJobId] = useState("");
  const work = useRef<AbortController | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const done = useRef(onDone);
  useEffect(() => { done.current = onDone; });
  useEffect(() => () => { work.current?.abort(); clearTimeout(timer.current); }, []);

  async function read(id: string, cancel: boolean) {
    const controller = work.current;
    if (!controller || controller.signal.aborted) return;
    clearTimeout(timer.current);
    const url = "/api/edge/jobs/" + encodeURIComponent(id);
    try {
      const response = cancel
        ? await api.post<EdgeJob>(url + "/cancel", {}, { signal: controller.signal })
        : await api.get<EdgeJob>(url, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setStatus(response);
      if (response.state === "running") timer.current = setTimeout(() => void read(id, false), 500);
      else {
        setBusy(false); setJobId("");
        if (response.error) setError(new ApiError({ ...response.error, status: 409 }));
        if (response.bench_id) done.current(response.bench_id);
      }
    } catch (cause) {
      if (controller.signal.aborted) return;
      setBusy(false); setJobId(""); setError(cause);
    }
  }

  async function start(body: StartBench) {
    if (busy) return;
    const controller = new AbortController();
    work.current?.abort();
    work.current = controller;
    setBusy(true); setStatus(undefined); setError(undefined);
    try {
      const { job_id } = await api.post<{ job_id: string }>("/api/edge/benches", body, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setJobId(job_id);
      await read(job_id, false);
    } catch (cause) {
      if (!controller.signal.aborted) { setBusy(false); setError(cause); }
    }
  }
  return { start, busy, status, error, cancel: () => void read(jobId, true) };
}
