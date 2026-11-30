import { api } from "../../api/client";
import type { EmbeddingInputEvidence, RunInfo } from "../../api/types";
import type { AnswerStatus, Coverage, Grade, Split } from "./api";

export type EncoderInput = { kind: "text"; text: string } | { kind: "query" | "passage"; id: string };
export type SavedInputKind = "query" | "passage";

export interface EncodingCounts {
  unique_passages: number;
  queries: number;
  omitted_passage_pieces: number;
  omitted_query_pieces: number;
  unknown_passage_pieces: number;
  unknown_query_pieces: number;
  invalid_passages: number;
  invalid_queries: number;
}

export interface Observation {
  version: 1;
  step: number;
  recipe: { version: 1; metric: "cosine"; top_k: 3; inventory: "split_intersection"; tie_break: "passage_id";
    tokeniser_sha256: string; context: number; batch_rows: number };
  splits: Partial<Record<"train" | "validation", {
    inventory_sha256: string; examined_queries: number; known_answer_queries: number; judged_pairs: number; candidate_pairs: number;
    success_at_3: { numerator: number; denominator: number; rate: number | null }; encoding: EncodingCounts;
    queries: { query_id: string; query_version: number; inventory_sha256: string; inventory_count: number;
      judged_count: number; first_known_answer_rank: number | null }[];
  }>>;
}

export interface EncoderTrace {
  shapes: Record<string, number[]>;
  ids: number[][];
  mask: boolean[][];
  token_embeddings: number[][][];
  position_embeddings: number[][][];
  block_input: number[][][];
  attention: number[][][][];
  head_indices: number[];
  query_positions: number[];
  attention_residual: number[][][];
  block_output: number[][][];
  hidden: number[][][];
  summed: number[][];
  count: number[];
  mean: number[][];
  norm: number[];
  vectors: number[][];
  valid: boolean[];
}

export interface EncodedInput {
  kind: EncoderInput["kind"];
  id: string | null;
  text: string;
  split: Split | null;
  query_version: number | null;
  source_url: string | null;
  pieces: { id: number; text: string; kind: "content" | "unknown" | "pad" }[];
  mask: boolean[];
  original_count: number;
  kept_count: number;
  omitted_count: number;
  unknown_count: number;
  vector_status: "valid" | "empty" | "near_zero_norm";
  coordinate: { index: number; sum: number; count: number; mean: number; norm: number; value: number };
  trace: EncoderTrace;
}

export interface StepReceipt { run_id: string; bundle_id: string; step: number; revision: string }
export interface InspectRequest {
  step: number;
  input: EncoderInput;
  against?: EncoderInput;
  head?: number;
  position?: number;
  coordinate?: number;
  pad_to?: number;
  confirm_private?: true;
}

export interface InspectReceipt extends StepReceipt {
  tokeniser_sha256: string;
  input: EncodedInput;
  against: EncodedInput | null;
  padding: { width: number; max_abs_difference: number; tolerance: number; within_tolerance: boolean;
    unpadded_count: number; padded_count: number } | null;
  similarity: { coordinate: number; contribution: number | null; cosine: number | null } | null;
  observation: Observation | null;
}

export interface UpdateTrace {
  version: 1;
  batch: { query_ids: string[]; passage_ids: string[]; query_input_ids: number[][]; query_input_mask: boolean[][];
    passage_input_ids: number[][]; passage_input_mask: boolean[][]; positive_mask: boolean[][]; allowed_mask: boolean[][] };
  temperature: number;
  query_vectors: number[][];
  passage_vectors: number[][];
  cosine: number[][];
  objective: { allowed_logsumexp: number[]; positive_logsumexp: number[]; probabilities: number[][];
    positive_mass: number[]; per_query: number[]; mean: number };
  coordinate: { token_id: number; column: number; gradient: number; gradient_after_clip: number;
    before: number; after: number; change: number };
}

export interface Update {
  step: number; loss: number; input_tokens: number; grad_norm: number; learning_rate: number;
  duration_seconds: number; trace: UpdateTrace;
}
export interface ReplayReceipt extends StepReceipt { standard: Update; alternate: Update | null }

export interface RankRow {
  passage_id: string; cosine: number | null; rank: number | null; grade: Grade | null; seen_in_update: boolean;
  invalid_reason: string | null; omitted_count: number; unknown_count: number; source_id: string;
  source_path: string; heading_path: string[]; source_url: string;
}
export interface RankArm {
  step: number; revision: string; observation: Observation | null; first_known_answer_rank: number | null;
  encoding: EncodingCounts; invalid_query_reason: string | null; unranked_count: number; rows: RankRow[];
}
export interface RankReceipt {
  run_id: string;
  bundle_id: string;
  query: { id: string; version: number; text: string; split: Split; coverage: Coverage; answer_status: AnswerStatus; source_url: string };
  inventory_sha256: string;
  inventory_count: number;
  judged_count: number;
  known_answer_count: number;
  held_back: boolean;
  earlier: RankArm;
  later: RankArm;
}

const path = (run: string, action: string) => `/api/runs/${encodeURIComponent(run)}/embedding/${action}`;

export const scratchApi = {
  inspect: (run: string, request: InspectRequest, signal: AbortSignal) => api.post<InspectReceipt>(path(run, "inspect"), request, { signal }),
  replay: (run: string, request: { step: number; alternate_temperature?: number; confirm_private?: true }, signal: AbortSignal) =>
    api.post<ReplayReceipt>(path(run, "next-update"), request, { signal }),
  evaluate: (run: string, request: { earlier_step: number; later_step: number; query_id: string; top_k: number; confirm_private?: true }, signal: AbortSignal) =>
    api.post<RankReceipt>(path(run, "evaluate"), request, { signal }),
};

export function inputEvidence(run: RunInfo): EmbeddingInputEvidence | undefined {
  const value = run.config.embedding_input_evidence as EmbeddingInputEvidence | undefined;
  return value?.version === 1 && value.bundle_id === run.config.pair_bundle_id ? value : undefined;
}

export function verifyStep(receipt: StepReceipt, run: RunInfo, bundle: string, step: number) {
  if (receipt.run_id !== run.id || receipt.bundle_id !== bundle || receipt.step !== step ||
      typeof receipt.revision !== "string" || !receipt.revision) {
    throw new Error("The reply did not match the chosen run, corpus and saved update. Try the exact selection again.");
  }
}

export const numberReading = (value: number) => Number(value.toPrecision(6)).toString();
