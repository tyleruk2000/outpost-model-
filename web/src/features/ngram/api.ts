import { api, ApiError } from "../../api/client";
import type { ErrorInfo, Token } from "../../api/types";

export const cataloguePath = "/api/ngram/models";
export const modelPath = (id: string) => cataloguePath + "/" + encodeURIComponent(id);
export const modelQuery = {
  queryKey: ["ngram", "models"],
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<{ models: ModelEntry[]; limits: Limits }>(cataloguePath, { signal }),
};

interface Split { text_sha256: string; ids_sha256: string; tokens: number }
export interface Evidence {
  dataset_fingerprint: string; tokeniser_sha256: string; splits: { train: Split; val: Split };
}
export interface Model {
  id: string; dataset_id: string; dataset_name: string; dataset_private: boolean;
  tokeniser_id: string; tokeniser_type: string; token_location_id: string;
  order: number; alpha: number; vocab_size: number; training_tokens: number;
  contexts: number; pairs: number; fit_seconds: number; saved_bytes: number; input_evidence: Evidence;
}
export type ModelEntry = Model | { id: string; error: ErrorInfo };
export interface Limits {
  max_training_tokens: number; max_validation_tokens: number; max_source_bytes: number; max_vocab_size: number;
  max_artifact_bytes: number; max_prompt_bytes: number; max_prompt_ids: number; max_new_tokens: number; default_new_tokens: number;
  max_tokeniser_bytes: number; max_token_piece_bytes: number; max_expanded_token_bytes: number;
}
export interface Inspection {
  tokens: Token[]; history_ids: number[]; candidate_id: number; candidate_text: string; candidate_count: number;
  alpha: number; vocab_size: number; numerator: number; denominator: number; row_total: number; probability: number;
  candidates: (Token & { count: number; probability: number })[];
}
export interface Draw { index: number; token: Token; history_ids: number[]; fitted_probability: number; sampled_probability: number }
export type ContinuationEvent = { prompt_ids: number[] } | Draw | {
  done: true; ids: number[]; text: string; text_edit: { remove_chars: number; append_from: number };
};
export type Policy = "ngram_short" | "gpt_short" | "gpt_native";
export interface Evaluation {
  model_id: string; reference: { run_id: string; step: number } | null;
  input_evidence: Evidence; target_count: number; first_index: number; last_index: number; target_id_sha256: string;
  scores: Partial<Record<Policy, { history_rule: string; max_history: number; mean_nats_per_target: number }>>;
  examples: { index: number; target_id: number; history_lengths: Partial<Record<Policy, number>>; losses: Partial<Record<Policy, number>> }[];
}
export interface Job<Result> {
  state: "running" | "failed" | "cancelled" | "completed"; stage: string; done: number; total: number; elapsed_seconds: number;
  contexts?: number; pairs?: number; error?: ErrorInfo; result?: Result;
}
export const serviceError = (error: ErrorInfo) => new ApiError({ ...error, status: 409 });
export const number = (value: number) => Number(value.toPrecision(6)).toString();
/**
 * A chance as a percentage to three significant figures (82.4%, 0.606%). A chance below
 * one keeps more figures until it no longer reads as 100%, so an uncertain token never
 * looks certain; the exact counts and denominator are shown beside it.
 */
export function percentage(value: number): string {
  for (let digits = 3; digits < 12; digits++) {
    const shown = Number((value * 100).toPrecision(digits));
    if (value >= 1 || shown < 100) return shown + "%";
  }
  return number(value * 100) + "%";
}
