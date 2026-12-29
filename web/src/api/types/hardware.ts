import type { RunConfig } from "./runs";
import type { Device } from "./system";

// ---------------------------------------------------------------- hardware (modellab/hardware.py)

/** The GPU part of a sample: `Machine._gpu`. Any figure that cannot be read is null. */
export interface GpuSample {
  kind: "mps" | "cuda";
  /** What the lab's tensors hold on the device. */
  allocated_bytes: number | null;
  /** What PyTorch (or, on a Mac, Metal) has set aside for the lab, its cache included. */
  reserved_bytes: number | null;
  /** How busy the card was, 0 to 100; NVIDIA only, from nvidia-smi. */
  utilisation: number | null;
  temperature_c: number | null;
  /** The card's memory; on a Mac, what Metal recommends one program use at most. */
  total_bytes: number | null;
  /** Why a figure is missing on this kind of GPU (PyTorch has no way to ask how busy Apple's is). */
  note?: string;
}

/** `hardware.sample`: one reading. */
export interface HardwareSample {
  /** Seconds since 1970 (Unix time). */
  t: number;
  /** The lab's share of the whole machine's processor time, 0 to 100: 100 is every hardware thread busy. */
  cpu_percent: number | null;
  /** The process's threads: PyTorch's compute threads, the server's, the event stream's and the sampler's. */
  threads: number | null;
  /** How many threads PyTorch computes with (`torch.get_num_threads()`). */
  torch_threads?: number | null;
  /** The machine's hardware threads (logical cores) and physical cores. */
  logical_cores?: number | null;
  physical_cores?: number | null;
  /** The RAM the lab's process holds. */
  rss_bytes: number | null;
  /** The machine's memory available to programs, and its total. */
  system_free_bytes: number | null;
  system_total_bytes: number | null;
  /** Null on the CPU. */
  gpu: GpuSample | null;
  /** Free space on the disk holding the run's folder (the data folder, for a live reading with no run). */
  disk_free_bytes: number | null;
}

/** A row of `hardware.jsonl`, also published live: `HardwareSampler.take_sample`. */
export interface RunHardwareRow extends HardwareSample {
  type: "run.hardware";
  run_id: string;
  /** The last step the run had reported when the reading was taken. */
  step: number;
  /** Seconds since this session of the run started, on a clock that never steps back. */
  elapsed_s?: number;
  /** Names the session (a run carried on has several), so its rows can be told from earlier ones'. */
  session?: string;
  /** What the run's folder holds: on the first row and then every 30 seconds. */
  run_bytes?: number | null;
}

/** `GET /api/hardware`: the active run's latest reading, or a fresh one with `run_id` and `device` null. */
export interface LiveHardware extends HardwareSample {
  run_id: string | null;
  device: Device | null;
  step: number | null;
}

/** `hardware.summarise`, kept with a run when it ends. */
export interface HardwareSummary {
  /** The highest of the two-second readings. */
  peak_rss_bytes: number | null;
  peak_gpu_bytes: number | null;
  /** All the tokens trained on over all the time the steps took. */
  mean_tokens_per_s: number | null;
  /** Elapsed time recorded across sessions, including pauses. */
  duration_s: number;
  /** A session was interrupted. Only the observed elapsed time is included. */
  duration_incomplete?: boolean;
  device: Device | (string & {});
  /** The session whose time `duration_s` last took in; null for none recorded. */
  session?: string | null;
}

/** `POST /api/runs`. */
export interface NewRun {
  kind: string;
  config: RunConfig;
}

/** A training step, reported by `training/loop.py`. */
export interface RunStepRow {
  type: "run.step";
  run_id: string;
  step: number;
  loss: number;
  lr: number;
  /** The gradient's size before clipping. */
  grad_norm: number;
  /** Limit used by this native GPT update. Zero switches clipping off. */
  grad_clip?: number;
  tokens_per_s: number;
  input_tokens?: number;
  step_duration_s?: number;
  epoch?: number;
  epochs_done?: number;
  weight_update_norm?: number;
  /** `weight_update_copy_s + weight_update_compare_s`. */
  weight_update_measure_s?: number;
  /** Where the weight movement was measured; absent on rows from before MPS was supported, which were all on the CPU. */
  weight_update_device?: "cpu" | "mps";
  /** Copying the weights before the update, and comparing them after it (lab-7va). */
  weight_update_copy_s?: number;
  weight_update_compare_s?: number;
  weight_update_unavailable?: "non_finite";
  /** With Record gradients by layer on: each part's gradient norm after clipping (`training/loop.py` `layer_gradient_norms`). */
  layer_grad_norms?: Record<string, number>;
}

/** Equal-width buckets from `min` to `max`: `training/loop.py` `histogram`. */
export interface Histogram {
  min: number;
  max: number;
  counts: number[];
}

/** One parameter tensor at an evaluation: `training/loop.py` `layer_stats`. */
export interface LayerStat {
  name: string;
  weight_norm: number;
  /** After clipping; null if the parameter had no gradient. */
  grad_norm: number | null;
  weight_hist: Histogram;
  grad_hist: Histogram | null;
}

/** An evaluation, reported by `training/loop.py` `evaluate`. */
export interface RunEvalRow {
  type: "run.eval";
  run_id: string;
  step: number;
  train_loss: number;
  val_loss: number;
  sample: string;
  /** Stored with new evaluations so the example can be generated again. */
  sample_settings?: { prompt: string; max_new_tokens: number; temperature: number; top_k: number | null; seed: number; use_cache: boolean; device: string };
  layers: LayerStat[];
}

/** `GET /api/runs/{id}/metrics`. */
export interface RunMetrics {
  steps: RunStepRow[];
  evals: RunEvalRow[];
  /** Every step the run reported saving; a step here with no file was removed since. */
  saved?: { checkpoints: number[]; snapshots: number[] };
  embedding_evals?: RunEmbeddingEvalRow[];
}

/** Publication hint. The verified measurements are read from an exact saved step. */
export interface RunEmbeddingEvalRow {
  type: "run.embedding_eval";
  run_id: string;
  step: number;
  revision: string;
  splits: Partial<Record<"train" | "validation", { examined_queries: number; known_answer_queries: number }>>;
}

/** One evaluation's losses and sample, without the layer statistics: `training/routes.py` `losses`. */
export interface RunLossEval {
  step: number;
  train_loss: number;
  val_loss: number;
  sample: string;
}

/** `GET /api/runs/{id}/losses`: the run's losses alone, for comparing runs. */
export interface RunLosses {
  steps: { step: number; loss: number }[];
  evals: RunLossEval[];
  /** Batch size times context length, to put runs on a tokens-seen axis; null for a kind without them. */
  tokens_per_step: number | null;
}

/**
 * What a run trained on, exactly: `datasets/provenance.py` `trained_on`, kept in a new
 * run's config as `trained_on` (runs made before it was recorded have none).
 */
export interface TrainedOn {
  dataset_private?: boolean;
  dataset_id: string;
  dataset_name: string;
  format_version: number;
  /** The hash over the dataset's content: the same text, split and cleaned the same way, gives the same one. */
  dataset_fingerprint: string;
  /** The SHA-256 of each split's text. */
  text_sha256: Record<string, string>;
  /** The cleaning steps the dataset was made with, in order. */
  cleaning: { name: string; options: Record<string, unknown> }[];
  tokeniser_id: string;
  /** The SHA-256 of the tokeniser's `tokeniser.json`. */
  tokeniser_sha256: string;
  /** How training windows are drawn: "random" or "epochs". */
  sampling: string;
  /** What the run's steps came to against its training text; null when a setting it needs was missing. Left out by runs recorded before it. */
  sampling_plan?: SamplingPlan | null;
  recorded_at: string;
}

/**
 * What a run's steps come to against its training text: `datasets/shards.py`
 * `sampling_plan`. Everything but `mode` and `tokens_per_step` is null when the number
 * of training tokens is not known (a byte-pair split not encoded yet), or the text is
 * too short for one batch of sequences.
 */
export interface SamplingPlan {
  mode: "random" | "epochs" | (string & {});
  train_tokens: number | null;
  tokens_per_step: number;
  /** One pass's tokens; for random windows, the training text's length. */
  tokens_per_epoch: number | null;
  /** For random windows, the steps one text's worth of tokens takes. */
  steps_per_epoch: number | null;
  /** For random windows, how many times the training text the run's tokens add up to, with repeats. */
  epochs: number | null;
  /** The plan in a sentence, or why it cannot be worked out. */
  summary: string | null;
}
