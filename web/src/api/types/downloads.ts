import type { ErrorInfo } from "./errors";
import type { Token } from "./shared";

// -------------------------------------------------------------- downloads and tasks

/** DownloadRecords.to_dto in downloads/records.py, including its damaged view. */
export type DownloadState = "queued" | "running" | "verifying" | "paused" | "needs_attention" | "completed" | "cancelled";
export interface Download {
  location_id?: string;
  location_name?: string;
  location_connected?: boolean;
  id: string;
  title: string;
  url: string;
  host: string | null;
  state: DownloadState;
  received_bytes: number;
  total_bytes: number | null;
  bytes_per_second: number | null;
  eta_seconds: number | null;
  message: string | null;
  error: ErrorInfo | null;
  attempts: number;
  attempts_allowed: number;
  next_attempt_at: string | null;
  purpose: { kind: "dataset"; dataset_id: string; key: string; source: number } | null;
  content_type: string | null;
  file_path: string;
  placed_at: string | null;
  placed: "moved" | "removed" | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string | null;
  damaged: boolean;
}

export interface DownloadSettings {
  download_location_id?: string;
  concurrency: number;
  rate_limit_bytes_per_second: number | null;
}

export interface DownloadLists {
  in_progress: Download[];
  needs_attention: Download[];
  history: Download[];
  history_total: number;
  set_aside: { id: string; reason: string }[];
}

export interface DownloadHistory {
  downloads: Download[];
  total: number;
  offset: number;
}

type DownloadPhase = "active" | "waiting" | "paused" | "attention";
export interface DownloadPlan extends DownloadSettings {
  bytes_per_second: number | null;
  assumed_bytes_per_second: number | null;
  basis: "measured" | "limit" | null;
  remaining_bytes: number;
  unknown_sizes: number;
  finishes_in_seconds: number | null;
  counts: Record<DownloadPhase, number>;
  queue: {
    id: string;
    title: string;
    state: DownloadState;
    phase: DownloadPhase;
    received_bytes: number;
    total_bytes: number | null;
    remaining_bytes: number | null;
    bytes_per_second: number | null;
    starts_in_seconds: number | null;
    finishes_in_seconds: number | null;
  }[];
  disk: { free_bytes: number | null; reserve_bytes: number; pending_bytes: number; free_after_bytes: number | null; enough: boolean };
}

export interface DownloadDetailData {
  download: Download;
  source: {
    url: string; host: string | null; served_by: string | null; final_url: string | null;
    content_type: string | null; etag: string | null; last_modified: string | null; resumed_at: number | null;
  } | null;
  integrity: { expected_bytes: number | null; size_ok: boolean | null; sha256_expected: string | null; sha256_actual: string | null; verified: boolean | null } | null;
  destination: {
    file_path: string; part_path: string; placed_at: string | null; placed: Download["placed"];
    data_dir: string; free_bytes: number | null; reserve_bytes: number;
  } | null;
  timing: {
    created_at: string; started_at: string | null; finished_at: string | null;
    average_bytes_per_second: number | null; peak_bytes_per_second: number | null;
  } | null;
  speed_history: { t: number; bytes_per_second: number }[];
  events: { at: string; state: DownloadState; detail?: string }[];
  attempts: { made: number; allowed: number; next_attempt_at: string | null } | null;
  rate_limit_bytes_per_second: number | null;
}

/** TaskBoard.tasks in tasks.py. Work that has finished drops off this board. */
export interface BackgroundTask {
  id: string;
  kind: "dataset_build" | "dataset_conversion" | "tokeniser_training" | "encoding" | "neuron_index" | "training" | "recorder" | "knowledge";
  title: string;
  state: "running" | "waiting" | "queued";
  subject: { dataset_id?: string; tokeniser_id?: string; run_id?: string; split?: string; step?: number; session_id?: string; turn_id?: string; knowledge_work_id?: string };
  stage: string | null;
  label: string | null;
  done: number | null;
  total: number | null;
  unit: string | null;
  rate_per_second: number | null;
  eta_seconds: number | null;
  started_at: string | null;
  updated_at: string | null;
  waiting_for?: { kind: "download"; download_id: string; state: DownloadState } | null;
  queue_position?: number;
}

/** A complete MLP neuron row and its output at one saved GPT token. */
export interface NeuronCalculation {
  run_id: string;
  step: number;
  position: number;
  layer: number;
  neuron: number;
  tokens: Token[];
  truncated: boolean;
  inputs: number[];
  weights: number[];
  products: number[];
  weighted_sum: number;
  bias: number;
  pre_activation: number;
  activation: number;
  activation_function: "gelu";
  dimensions: { input_width: number; neurons: number; layers: number; context: number };
  uses_residual: boolean;
  uses_layer_norm: boolean;
}
