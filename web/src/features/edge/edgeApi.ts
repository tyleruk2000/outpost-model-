/**
 * The speed, size and quality lesson's calls that are the person's own actions (lab-4gh.9,
 * phase 3). The screen itself, with its queries of `/api/edge`, is phase 4.
 *
 * - `timeOllamaReply`: one reply timed in the local Ollama (`POST /api/edge/ollama-reference`),
 *   sent only from the person's button. The server makes the calls; this page never
 *   contacts Ollama.
 * - `timeChatReplyThroughLab`: one Chat reply through the lab's own route, timed on the
 *   browser's clock from just before sending to the first token's event, beside the
 *   server's own figures for the same reply. Both clocks are on this computer, over the
 *   loopback; the difference is the lab's HTTP, the server's work before its clock starts,
 *   and the browser reading the stream, not a network between two places.
 */

import { api, ApiError } from "../../api/client";
import type { ChatMeasurement, ChatRequest } from "../../api/types";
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
