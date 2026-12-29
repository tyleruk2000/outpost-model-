import type { Download, DownloadSettings } from "./downloads";
import type { ErrorInfo } from "./errors";
import type { RunEmbeddingEvalRow, RunEvalRow, RunHardwareRow, RunStepRow } from "./hardware";
import type { RunStatus } from "./runs";
import type { HubLessonEvent } from "./hubLesson";

// ---------------------------------------------------------------- live events (GET /api/events)

export interface RunCheckpointEvent {
  type: "run.checkpoint";
  run_id: string;
  step: number;
}

/** Published by `training/loop.py` `save_snapshot` whenever it saves a snapshot. */
export interface RunSnapshotEvent {
  type: "run.snapshot";
  run_id: string;
  step: number;
}

/** Published by `training/worker.py` at every change of status. */
export interface RunStatusEvent {
  type: "run.status";
  run_id: string;
  status: RunStatus;
  error: ErrorInfo | null;
}

/** Published by `tokenisers/store.py` while a byte-pair tokeniser trains. */
export interface TokeniserProgressEvent {
  type: "tokeniser.progress";
  tokeniser_id: string;
  /** Merges learned so far. */
  done: number;
  /** Merges to learn in all. */
  total: number;
}

export interface TokeniserReadyEvent {
  type: "tokeniser.ready";
  tokeniser_id: string;
}

/** The reason is stored on the tokeniser: fetch it to show it. */
export interface TokeniserFailedEvent {
  type: "tokeniser.failed";
  tokeniser_id: string;
}

/** Published once by the worker when the disk holding a run's folder runs low (`code` "disk_low"). */
export interface RunWarningEvent extends ErrorInfo {
  type: "run.warning";
  run_id: string;
  step: number;
}

/** Published by `datasets/encoded.py` while a dataset's split is cut into a tokeniser's ids (counted in characters). */
export interface EncodingProgressEvent {
  type: "encoding.progress";
  dataset_id: string;
  tokeniser_id: string;
  split: string;
  done: number;
  total: number;
}

/** One non-overlapping interval of GPT training phases, stored with the hardware readings. */
export type TrainingPhase = "data" | "transfer" | "forward" | "backward" | "optimiser" | "weight_measurement" | "evaluation" | "checkpoint" | "snapshot" | "other";
export interface RunPhaseRow {
  type: "run.phases";
  run_id: string;
  session: string;
  start_step: number;
  step: number;
  steps: number;
  /** Rows written before the weight measurement had its own phase (lab-7va) lack `weight_measurement`. */
  seconds: Record<Exclude<TrainingPhase, "weight_measurement">, number> & { weight_measurement?: number };
  elapsed_s: number;
  device: string;
  read_mode: "memory" | "mapped";
  location_name: string;
  logical_bytes: number;
  logical_mb_per_s: number | null;
}

/** Published by `training/retention/apply.py` `announce` after saved files were removed on confirmation. */
export interface RunCheckpointRemovedEvent {
  type: "run.checkpoint_removed";
  run_id: string;
  removed: { format: "checkpoint" | "snapshot"; step: number }[];
}

export type RunEvent = RunPhaseRow | RunStepRow | RunEvalRow | RunEmbeddingEvalRow | RunCheckpointEvent | RunSnapshotEvent | RunStatusEvent | RunHardwareRow | RunWarningEvent | RunCheckpointRemovedEvent;
export type TokeniserEvent = TokeniserProgressEvent | TokeniserReadyEvent | TokeniserFailedEvent;
/** Published by `inspect/neurons.py` while a neuron index is scanned (counted in windows). */
export interface NeuronsProgressEvent {
  type: "neurons.progress";
  run_id: string;
  step: number;
  phase: "scanning";
  done: number;
  total: number;
}

export interface NeuronsReadyEvent {
  type: "neurons.ready";
  run_id: string;
  step: number;
  windows: number;
}

export interface NeuronsFailedEvent {
  type: "neurons.failed";
  run_id: string;
  step: number;
  error: ErrorInfo;
}

export type NeuronsEvent = NeuronsProgressEvent | NeuronsReadyEvent | NeuronsFailedEvent
  | { type: "neurons.stopped"; run_id: string; step: number };

/** Background work reported by the dataset builder and converter. */
export type DatasetWorkEvent =
  | { type: "dataset.progress"; dataset_id: string; stage: string; label?: string | null; done: number; total: number | null }
  | { type: "dataset.ready" | "dataset.failed" | "dataset.converted" | "dataset.conversion_failed"; dataset_id: string };

export type DownloadEvent =
  | { type: "download.updated"; download_id: string; download: Download }
  | { type: "download.removed"; download_id: string }
  | { type: "downloads.settings"; settings: DownloadSettings };

/** The last reading for a run's archive or restore. A full byte count still needs verification. */
export interface StorageProgress {
  type: "storage.progress";
  run_id: string;
  action: "archive" | "restore";
  status: "running" | "done" | "failed";
  done: number;
  total: number;
  error: ErrorInfo | null;
}

export interface StorageItem {
  type: "run" | "dataset" | "tokeniser" | "upload" | "knowledge" | "outpost_chat" | "agents";
  id: string;
  name: string;
  bytes: number | null;
  archived: boolean | null;
  archived_bytes?: number;
  /** A run only: whether its input was private, or null when its record cannot be read. */
  private?: boolean | null;
  /** A run only: whether its saved steps hold a copy of its corpus text, not only weights. */
  saved_steps_hold_text?: boolean;
  /** A dataset or tokeniser only: the name the control lab that sent it gave itself ("" for none), or null when none sent it. */
  received_from?: string | null;
  /** The agents item only: the bytes of the gateway's files among its own (`agents/gateway/`), or null when they could not be measured. */
  gateway_bytes?: number | null;
  error?: ErrorInfo;
}

/** Everything in the data folder the stored items do not count, one top-level entry each. */
export interface StorageRest {
  type: "other";
  /** The entry's name in the data folder ("ngram", "settings.json"). */
  id: string;
  name: string;
  bytes: number;
  /** For `chat-tuning-jobs` only: the part of `bytes` that is the chat children's own
   * copies of saves, which nothing but Delete lab data removes. */
  save_copies_bytes?: number;
}

export interface StorageInfo {
  data_dir: string;
  free_bytes: number;
  total_bytes: number;
  archive: { path: string; connected: boolean; free_bytes: number | null } | null;
  items: StorageItem[];
  /** With `items`, adds up to the whole data folder (server: storage_routes._the_rest). */
  rest?: StorageRest[];
  transfers: StorageProgress[];
}

export interface RecorderEvent {
  type: "recorder.operation";
  id: string;
  kind: "model_assets" | "prepare" | "start" | "check" | "stop" | "import" | "turn";
  state: "running" | "succeeded" | "failed" | "cancelled";
  session_id: string | null;
  turn_id: string | null;
  cancel_requested: boolean;
}
export type LabEvent = { type: "lab.reset" } | StorageProgress | RunEvent | TokeniserEvent | EncodingProgressEvent | NeuronsEvent | DatasetWorkEvent | DownloadEvent | RecorderEvent | HubLessonEvent;
