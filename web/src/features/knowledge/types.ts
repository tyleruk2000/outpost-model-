import type { ErrorInfo, GenStep } from "../../api/types";

export type Collection = "snapshots" | "searches" | "comparisons";
export type Level = "Beginner" | "Technical" | "Developer";
export type Recipe = { size: number; overlap: number };
export type Split = "train" | "val";
export interface Evidence { id: string; digest: string; private: boolean; schema_version: 1 }
export interface SourceLabel {
  kind: string; label: string; archive_name: string | null; archive_path: string | null; portable_import: boolean;
}
/** The rows of a Hub split in a grouped record (`knowledge/types.py` `RowRange`): numbered from 1
 * in the order the dataset read them, the held-back rows after the training rows. */
export interface RowRange { first: number; count: number }
export interface SourceRecord {
  id: string; split: Split; origin: "prepared_document" | "flattened_split" | "hub_rows"; document_index: number | null;
  document: string; source_index: number | null; document_start: number; text: string; characters: number;
  utf8_bytes: number; digest: string;
  /** Only on a record of grouped Hub rows. */
  rows?: RowRange;
}
export interface Chunk {
  id: string; record_id: string; split: Split; start: number; end: number; text: string;
  characters: number; utf8_bytes: number; digest: string;
  boundary: "record_end" | "paragraph" | "whitespace" | "hard_limit";
}
export interface Snapshot extends Evidence {
  dataset: {
    id: string; name: string; fingerprint: string; metadata_sha256: string; format_version: 1 | 2;
    sources: SourceLabel[];
    splits: { split: Split; text_sha256: string; characters: number; utf8_bytes: number; separator_characters: number }[];
  };
  recipe: Recipe; records: SourceRecord[]; chunks: Chunk[];
  /** Only when a row-rule Hub split was read in groups of consecutive rows. */
  row_groups?: { rule: "consecutive_rows"; rows_per_record: number };
  totals: { records: number; chunks: number; characters: number; utf8_bytes: number; empty_records: number; separator_characters: number };
  lexical: { chunk_count: number; total_terms: number; average_chunk_length: number; normalisation_version: string;
    chunk_lengths: number[]; document_frequencies: [string, number][] };
}

export interface Encoding {
  encoded_prefix: string; token_ids: number[]; unknown_positions: number[];
  original_count: number; omitted_count: number; pooled_norm: number; coordinates: number[];
  invalid_reason: "empty" | "near_zero_norm" | null;
}
export type PinnedEncoder = { kind: "scratch_encoder"; run_id: string; step: number; revision: string;
  context: 64; dimensions: 32; private: boolean; tokeniser_sha256: string; bundle_id: string };
export type Bm25Identity = { kind: "bm25"; normalisation_version: string; k1: number; b: number; average_chunk_length: number };
export type Retrieval = { kind: "bm25" } | { kind: "base_minilm" } |
  { kind: "scratch_encoder"; run_id: string; step: number; expected_revision: string };
export type MiniLMIdentity = { kind: "base_minilm"; evidence_version: 1; dimensions: 384;
  repository: string; revision: string; licence: string; policy: string; tokeniser_sha256: string; asset_sha256: Record<string, string> };
export interface MiniLMEncoding {
  pieces: string[]; token_ids: number[]; content_count: number; retained_utf16_units: number;
  omitted_utf16_units: number; coordinates: number[]; pooled_norm: number;
  invalid_reason: "empty" | "near_zero_norm" | null;
  stretches: { content_start: number; content_end: number; input_ids: number[]; attention_mask: (0 | 1)[];
    mean: number[]; pooled_norm: number }[];
}
export interface MiniLMSetup {
  runtime_present: boolean; asset_directory_present: boolean; repository: string; revision: string; licence: string;
  total_bytes: number; source_url: string; default_destination: string; runtime_directory: string;
}
export type SearchTimings = Record<"source_load_ms" | "asset_verification_ms" | "encoder_input_ms" | "model_load_ms" |
  "encoding_question_ms" | "encoding_passages_ms" | "scoring_ms" | "projection_ms", number | null>;
export interface Candidate {
  chunk_id: string; rank: number | null; score: number | null;
  reason: "no_matching_terms" | "invalid_query" | "invalid_chunk" | null;
  bm25: { chunk_length: number; length_correction: number | null; term_counts: [number, number][]; term_scores: number[] } | null;
  dense: { encoding: Encoding; dot_product: number | null; coordinate_products: number[] | null; query_norm: number; chunk_norm: number } | null;
  minilm?: { encoding: MiniLMEncoding; dot_product: number | null; query_norm: number; chunk_norm: number };
}
export interface ProjectionEvidence {
  method: "pca"; dimensions: 2; source_dimensions: 32 | 384; fit: "valid_passages"; valid_passage_count: number;
  explained_variance_ratio: [number, number] | null; points: { chunk_id: string; x: number; y: number }[];
  query: { x: number; y: number } | null;
  unavailable_reason: "too_few_valid_passages" | "zero_variance" | "rank_deficient" | "numerical_failure" | null;
  query_unavailable_reason: "invalid_query" | null;
}
export interface ProjectionSpace {
  available_axes: 0 | 1 | 2 | 3; explained_variance_ratio: number[];
  points: { chunk_id: string; coordinates: number[] }[]; query: { coordinates: number[] } | null;
  unavailable_reason: ProjectionEvidence["unavailable_reason"];
}
export interface SearchReceipt extends Evidence {
  snapshot_id: string; snapshot_digest: string; question: string; retrieval: Bm25Identity | PinnedEncoder | MiniLMIdentity; top_k: number;
  candidate_count: number; candidates: Candidate[]; selected_chunk_ids: string[];
  query_terms: { term: string; query_count: number; document_frequency: number; idf: number }[];
  encoded_query: Encoding | null; projection?: ProjectionEvidence; elapsed_ms: number;
  minilm_query?: MiniLMEncoding; projection_space?: ProjectionSpace; timings?: SearchTimings;
  no_match_reason: "empty_query" | "no_matching_terms" | "invalid_query" | "no_valid_chunks" | null;
}

export type NativeChoice = { kind: "native"; run_id: string; step: number; expected_revision: string };
export type OllamaChoice = { kind: "ollama"; model: string; digest: string };
export type Model = NativeChoice | OllamaChoice;
export type PinnedNative = { kind: "native"; run_id: string; step: number; revision: string; architecture: { block_size: number }; private?: boolean };
export type OllamaModel = {
  model: string; digest: string; capabilities: string[]; context_length: number | null;
  architecture: string | null; details: Record<string, unknown>;
};
export type OllamaConnection = {
  version: string; endpoint: string; local_only_attested: boolean; models: OllamaModel[]; listing_truncated: boolean;
};
export type Generation = { max_new_tokens: number | null; temperature: number; top_k: number | null; seed: number; num_ctx: number };
export type WindowPolicy = "require_fit" | "take_suffix";
export type Mode = "with_without" | "model_only";
export interface PromptRequest {
  search_id: string; selected_chunk_ids: string[]; model: Model; generation: Generation;
  window_policy: WindowPolicy; mode: Mode; confirm_private: boolean;
  /** Sent when the person left Context policy at its default (server/modellab/knowledge/native.py _prepare). */
  allow_policy_fallback?: true;
}
export type ArmName = "without_passages" | "with_passages";
export interface SourceCopy { id: string; text: string }
export interface PromptArm {
  name: ArmName; text: string; messages: { role: string; content: string }[];
  segments: { kind: string; start: number; end: number; chunk_id: string | null }[];
  payload?: Record<string, unknown>; ids?: number[]; decoded_input?: string; first_window_decoded_input?: string;
  pieces?: { id: number; text: string; byte_start: number; byte_end: number; kind: string }[];
  included_chunk_ids: string[]; omitted_chunks: { chunk_id: string; reason: string }[];
  first_window_chunk_ids?: string[];
  passage_windows?: { chunk_id: string; token_start: number; token_end: number; first_window: "full" | "partial" | "omitted" }[];
  context: {
    capacity: number; input_tokens: number | null; output_budget: number;
    strict_through_output: boolean; tokenisation: "exact_saved_tokeniser" | "provider_internal_unknown";
    fit?: "unverified"; effective_first_tokens?: number; omitted_input_tokens?: number;
    unknown_tokens?: number; window_policy?: WindowPolicy;
  };
}
export interface PromptPreview {
  model: Model; identity: Record<string, unknown>; question: string; mode: Mode; generation: Generation;
  arms: PromptArm[]; weights_change: false; snapshot_id: string; snapshot_digest: string;
  /** The default reply budget the lab GPT lowered to fit the work limit (server/modellab/knowledge/native.py _prepare), or null. */
  output_lowered_from?: number | null;
  /** The lab GPT's policy actually used, and the default it replaced when that could not fit, or null. */
  window_policy?: WindowPolicy; window_policy_changed_from?: WindowPolicy | null;
  search_id: string; search_digest: string; selected_chunk_ids: string[]; source_map: SourceCopy[];
  private: true; privacy_reason: string; digest: string; provider_preview_digest: string | null;
}
export type WorkKind = "prepare" | "search" | "compare";
export type Terminal = "complete" | "cancelled" | "failed";
export type WorkState = "running" | "stopping" | Terminal;
export interface JobStatus {
  id: string; kind: WorkKind; state: WorkState; stage: string; done: number | null; total: number | null;
  result_id: string | null; error: ErrorInfo | null; started_at: string; finished_at: string | null;
}
export interface AnswerArm {
  name: ArmName; state: Terminal; output: string; output_ids?: number[];
  events?: (GenStep & { output_so_far: string; omitted_prompt_tokens: number })[];
  thinking?: string; done_reason?: string | null;
  markers?: { valid: { marker: number; chunk_id: string; first_window?: "full" | "partial" }[];
    omitted?: { marker: number; chunk_id: string; first_window: "omitted" }[]; unknown: number[]; meaning: string };
  context?: { fit: "unverified"; configured_num_ctx: number; reported_truncation: boolean | null;
    truncate_disabled: boolean; shift_disabled: boolean };
  metrics?: Record<string, string | number | null>;
  identity_verified_after: boolean;
}
export interface Comparison extends Evidence {
  snapshot_id: string; search_id: string; state: Terminal; created_at: string; preview: PromptPreview;
  arms: AnswerArm[]; error: ErrorInfo | null;
  measurements?: { input_preview_wall_ms?: number | null };
}

export type EvidenceMap = { snapshots: Snapshot; searches: SearchReceipt; comparisons: Comparison };
export type Summary = { id: string; unavailable: true } | {
  id: string; private: boolean; digest: string; bytes: number; unavailable?: false;
  dataset_id?: string; snapshot_id?: string; search_id?: string; record_count?: number; chunk_count?: number;
  retrieval_kind?: Retrieval["kind"]; selected_count?: number; candidate_count?: number;
  state?: Terminal; model_kind?: Model["kind"] | null; mode?: Mode | null; created_at?: string;
};
export type Catalogue = Record<Collection, { items: Summary[]; next: string | null }> & { limits: Record<string, number> };
