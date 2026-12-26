import type { ErrorInfo } from "./errors";
import type { Histogram } from "./hardware";

// ---------------------------------------------------------------- datasets

export interface DatasetFile {
  path: string;
  chars: number;
  source?: number;
  format?: string;
  source_chars?: Record<string, number>;
  stored_documents?: { train: number; val: number };
}

export interface SkippedFile {
  path: string;
  reason: string;
  source?: number;
}

export interface DatasetSourceSummary {
  archive_name?: string;
  archive_path?: string;
  endpoint?: string;
  passage_id?: number;
  heading?: string;
  captured_at?: string;
  sha256?: string;
  location_id?: string;
  storage_mode?: "in_place" | "copy";
  relative_path?: string;
  type: string;
  label: string;
  files: number;
  chars: number;
  path?: string;
  imported_from?: string;
  url?: string;
  final_url?: string;
  content_type?: string;
  download_id?: string;
  fetched_at?: string;
  bytes?: number;
  origin?: string;
  extensions?: string[];
  text_column?: string | null;
  licence?: string | null;
  hub_id?: string;
  revision?: string | null;
  renamed_from?: string | null;
  parquet_revision?: string | null;
  config?: string;
  split?: string;
  columns?: string[];
  rows?: number;
  rows_total?: number | null;
  taken?: string;
  note?: string | null;
  start_url?: string;
  path_prefix?: string;
  max_pages?: number;
  pages?: { url: string; status: string; fetched_at: string; final_url?: string; bytes?: number; reason?: string; duplicate_of?: string }[];
  notes_export?: string | null;
  titles?: string[] | null;
  title_prefix?: string | null;
  article_count?: number | null;
}

export interface DatasetStats {
  words: number;
  chars: number;
  lines: number;
  distinct_chars: number;
  top_chars: [string, number][];
  top_words: [string, number][];
  words_approximate?: boolean;
  word_fragments?: boolean;
  by_source?: { source: number; chars: number; share: number }[];
  by_format?: { format: string; chars: number; share: number }[];
  word_ranks?: [number, number][];
  line_lengths?: Histogram | null;
}

export interface DatasetSearchResult {
  matches: { document: string; position: number; before: string; match: string; after: string }[];
  count: number;
  next: { file: number; group: number } | null;
  position_unit: "byte" | "character";
}

/** Whether a dataset can be trained on yet: `datasets/store.py` `Status`. */
export type DatasetStatus = "ready" | "building" | "failed";

export type DatasetProcessor = "python" | "spark";

/** The checked v1 receipt saved for a successful Spark split. */
export interface SparkDatasetReceipt {
  schema_version: 1;
  engine: "spark";
  engine_version: string;
  documents: number;
  train_chars: number;
  validation_chars: number;
  elapsed_seconds: number;
  source_sha256: string;
  output_sha256: string;
}

/** GET /api/datasets/processors checks installation files without running Spark. */
export interface DatasetProcessors {
  default: "python";
  python: { available: true };
  spark: {
    available: boolean;
    reason: "platform_unsupported" | "not_configured" | "runtime_incomplete" | null;
    source_types: DatasetSource["type"][];
    limits: { documents: number; document_utf8_bytes: number; total_utf8_bytes: number };
  };
}

/** `datasets/store.py` `DatasetInfo`: `GET /api/datasets`, `GET /api/datasets/{id}`. */
export interface DatasetInfo {
  source_availability?: { connected: boolean; message?: string; hint?: string };
  id: string;
  name: string;
  /** The first folder source, when present. */
  source_dir: string | null;
  files: DatasetFile[];
  skipped: SkippedFile[];
  train_chars: number;
  val_chars: number;
  created_at: string;
  preview: string;
  sources?: DatasetSourceSummary[];
  /** Optional preparation history saved by datasets/cleaning.py. */
  cleaning?: { steps: { name: string; label?: string }[]; passages_in?: number; passages_out?: number } | null;
  stats?: DatasetStats | null;
  private?: boolean;
  format_version?: number;
  fingerprint?: string | null;
  /** `hub_unit: "row"` from the row rule (records.split_rule): each Hub row a document, held back whole.
   * A dataset that read a Hub split without it kept each split as one document. */
  split_rule?: { rule: string; unit: string; seed: number | null; validation_fraction: number | null; stored_split_rows?: boolean; hub_unit?: "row" } | null;
  converted?: { at: string; old_files: string[]; old_files_kept: boolean } | null;
  /** Only a ready dataset can be tokenised or trained on. Left out by fixtures written before datasets had states. */
  status?: DatasetStatus;
  /** Why building failed, when the status is "failed". */
  error?: ErrorInfo | null;
  /** Omitted by older datasets, which used Python. */
  processor?: DatasetProcessor;
  processor_receipt?: SparkDatasetReceipt | null;
  /** Latest preparation attempt only; absent for builds made before measurement. */
  build_report?: DatasetBuildReport | null;
  /** Set only on a machine, for a dataset a control lab sent it (fleet access). */
  received_from?: { controller: string; controller_name: string; at: string; train: string; validation: string } | null;
}

/** Observations of preparation, not model training or whole-machine resource use. */
export interface DatasetBuildReport {
  version: 1;
  attempt_id: string;
  processor: "python" | "spark";
  outcome: "building" | "ready" | "failed" | "cancelled" | "interrupted";
  started_at: string;
  ended_at: string | null;
  wall_ms: number | null;
  observed_ms: number;
  cpu_ms: number | null;
  orchestration_cpu_ms: number | null;
  child_cpu_ms: number | null;
  peak_sampled_rss_bytes: number | null;
  gpu: "not_used" | "unavailable";
  minimum_sample_interval_ms: number;
  samples_dropped: number;
  stages: { stage: "sources" | "read" | "spark" | "publish"; start_ms: number; end_ms: number | null }[];
  samples: { elapsed_ms: number; cpu_percent: number | null; rss_bytes: number | null; process_count: number }[];
  coverage: {
    cpu: "complete" | "partial" | "unavailable";
    memory: "sampled" | "partial" | "unavailable";
    children_started: number;
    children_observed: number;
    children_completed: number;
    descendants_observed: number;
    descendants_may_be_unobserved: boolean;
    download_worker_excluded: boolean;
  };
  output: { record_files: number; record_bytes: number } | null;
}

/** The fields accepted by datasets/sources.py, in the order to gather them. */
export interface HubDatasetSource {
  type: "hub";
  id: string;
  config: string;
  split: string;
  columns: string[];
  max_bytes: number;
  confirmed_bytes?: number;
}

export type DatasetSource =
  | { type: "sample" }
  | { type: "folder"; path: string; location_id?: string; storage_mode?: "in_place" | "copy"; extensions?: string[]; text_column?: string }
  | { type: "upload"; id: string; text_column?: string }
  | { type: "text"; title: string; text: string }
  | { type: "url"; url: string; text_column?: string; confirmed_bytes?: number | "unknown"; confirmed_limit_bytes?: number }
  | { type: "public"; id: string; confirmed_bytes?: number }
  | { type: "site"; start_url: string; path_prefix: string; max_pages: number; same_host_only: true }
  | { type: "outpost"; path: string; notes_export?: string }
  | { type: "outpost_mcp"; receipt_id: string }
  | { type: "export"; path: string }
  | ({ type: "zim"; path: string } & ({ article_count: number } | { title_prefix: string } | { titles: string[] }))
  | HubDatasetSource;

export type DatasetCleaningStep =
  | { name: "nfc" | "control_characters" | "invisible_characters" | "whitespace" | "exact_duplicates" }
  | { name: "min_length"; min_chars?: number }
  | { name: "near_duplicates"; threshold?: number }
  | { name: "language"; script?: "latin" | "cyrillic" | "greek"; min_share?: number };

/** POST /api/datasets also accepts the original single-folder request. */
export interface NewDataset {
  name: string;
  sources?: DatasetSource[];
  private?: boolean;
  cleaning?: DatasetCleaningStep[];
  source_dir?: string | null;
  processor?: DatasetProcessor;
}

/** `GET /api/datasets/default-source`. */
export interface DefaultSource {
  path: string;
  exists: boolean;
}
