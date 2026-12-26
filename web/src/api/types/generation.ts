import type { ErrorInfo } from "./errors";
import type { AblationRequest } from "./inspection";
import type { GenStep } from "./shared";

// ---------------------------------------------------------------- generation and chat

export type SavedModelFormat = "checkpoint" | "snapshot";

/** Options shared by generation and chat: `chat/routes.py` `GenerateOptions`. */
export interface GenerateOptions {
  confirm_private?: boolean;
  run_id: string;
  step?: number | null;
  format?: SavedModelFormat;
  /** 1 to 500; 100 if left out. */
  max_new_tokens?: number;
  temperature?: number;
  /** null or 0 keeps every token. */
  top_k?: number | null;
  seed?: number;
  use_cache?: boolean;
  /** Step index (as a string key in JSON) to the token id to take there. */
  forced?: Record<number, number>;
}

/** `POST /api/generate` body. */
export interface GenerateRequest extends GenerateOptions {
  /** The text to continue, or its token `ids` used as they are: exactly one of the two. */
  text?: string;
  ids?: number[];
  /** Verify the saved file before continuing a recorded native Chat decision. */
  expected_revision?: string;
  /** Parts of the model to switch off while it writes (then without the key-value cache); omit for the whole model. */
  ablation?: AblationRequest;
}

export type MessageRole = "you" | "model";

export interface ChatMessage {
  role: MessageRole;
  text: string;
  /** A model reply's own token ids (its done event's `ids`), read as they are instead of the text cut again. */
  ids?: number[];
}

/** `POST /api/chat` body. The last message must be the person's. */
export interface ChatRequest extends GenerateOptions {
  inspect_reply?: boolean;
  measure_inference?: boolean;
  messages: ChatMessage[];
}

/** Where one part of a chat script comes from: `chat/routes.py` `Segment`. */
export type ContextSegmentKind = "system" | "you" | "model" | "cue";

/**
 * One part of the script the model reads, in order: a line of it, as a run of its token
 * ids. `turn` is the line's place among the messages sent (the cue's is one past the
 * last: the place the reply takes; a system line's is its place among the system
 * texts). `start` is its first token as an offset into the prompt's ids.
 */
export interface ContextSegment {
  kind: ContextSegmentKind;
  turn: number;
  tokens: number;
  start: number;
}

/** What the model reads, as the prompt event gives it (`chat/routes.py` `context`). */
export interface PromptContext {
  segments: ContextSegment[];
  /** The model's context length, `block_size`: the most tokens it reads at once. */
  window: number;
  /** How many tokens the script is. */
  total: number;
  /** How many at its front the model cannot see as it writes the reply's first token: max(0, total − window). */
  dropped: number;
}

/** First event of a chat stream: the exact text the model was given, and how much of it the model reads. */
export interface ReplyGeneration {
  run_id: string;
  step: number | null;
  revision: string | null;
  format?: SavedModelFormat;
  /** Identifies which implementation generated this reply, independently of today's catalogue. */
  native_gpt?: boolean;
  temperature: number;
  top_k: number | null;
  seed: number;
  use_cache: boolean;
  max_new_tokens: number;
  forced: Record<string, number>;
}

export interface PromptEvent extends Partial<PromptContext> {
  generation?: ReplyGeneration;
  measurement?: ChatMeasurement;
  prompt: string;
  /** The prompt as the token ids the model read. */
  ids?: number[];
}

/** Last event of a successful stream. For chat, `text` is the reply alone and `ids` its own tokens, without the line's end. */
export interface DoneEvent {
  stop_reason?: "newline" | "token_limit";
  done: true;
  text: string;
  ids?: number[];
  total_ms: number;
  /** Generation only: whether any part of the model was switched off for it. */
  ablated?: boolean;
  measurement?: ChatMeasurement;
}

export interface ChatMeasurement {
  version: 1;
  scope: "lab_server_process";
  device: "cpu";
  complete: boolean;
  model_load: "loaded" | "cached" | null;
  model_load_ms: number | null;
  token_preparation_ms: number | null;
  first_token_wall_ms: number | null;
  time_to_first_token_ms: number | null;
  later_tokens_wall_ms: number | null;
  reply_work_wall_ms: number;
  process_cpu_ms: number;
  prompt_tokens: number;
  generated_tokens: number;
  baseline_rss_bytes: number | null;
  peak_sampled_rss_bytes: number | null;
  rss_samples_taken: number;
  minimum_sample_interval_ms: 100;
  overlap: { native_chat: boolean; training: boolean; knowledge: boolean };
  samples?: { elapsed_ms: number; rss_bytes: number }[];
  overflow: { count: number; from_ms: number; through_ms: number; min_rss_bytes: number; max_rss_bytes: number } | null;
}

export interface ChatStepEvent extends GenStep {
  reply_prefix?: string;
  measurement?: ChatMeasurement;
}

/** Ends a stream that failed after it began. */
export interface StreamErrorEvent {
  error: ErrorInfo;
}

/** Every event of `/api/generate`. */
export type GenerateEvent = GenStep | DoneEvent;
/** Every event of `/api/chat`. */
export type ChatEvent = PromptEvent | ChatStepEvent | DoneEvent;
