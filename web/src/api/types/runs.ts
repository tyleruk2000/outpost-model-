import type { ErrorInfo } from "./errors";
import type { HardwareSummary } from "./hardware";
import type { Device } from "./system";

// ---------------------------------------------------------------- runs

export type RunStatus = "queued" | "running" | "paused" | "stopped" | "finished" | "failed" | "interrupted";

/** A GPT run's settings, as the Train form sends them (`kinds/gpt_kind.py` `FIELDS`). */
export interface GPTConfig {
  dataset_id: string;
  tokeniser_id: string;
  n_layer: number;
  n_head: number;
  n_embd: number;
  block_size: number;
  dropout: number;
  batch_size: number;
  steps: number;
  learning_rate: number;
  warmup_steps: number;
  weight_decay: number;
  grad_clip: number;
  seed: number;
  eval_interval: number;
  checkpoint_interval: number;
  /** 0 for none; left out by runs made before snapshots. */
  snapshot_interval?: number;
  /** Optional CPU measurement. When absent, updates take no extra tensor copies. */
  measure_weight_updates?: boolean;
  sample_prompt: string;
  device: "auto" | Device;
  /** The break-it switches: true keeps the part. Left out by runs made before switches, which keep every part. */
  use_position?: boolean;
  use_causal_mask?: boolean;
  use_residual?: boolean;
  use_layer_norm?: boolean;
  use_mlp?: boolean;
  tie_weights?: boolean;
}

/** A run's settings: any kind's, so a plain record; a GPT run's is a `GPTConfig`. */
export type RunConfig = Record<string, unknown> & {
  /** Record gradients by layer: `training/loop.py` adds `layer_grad_norms` to each step's row when true. */
  record_layer_gradients?: boolean;
};

/** `training/runs.py` `RunInfo`: `GET /api/runs`, `GET /api/runs/{id}`, and every run action. */
export interface RunInfo {
  checkpoint_operation_pending?: boolean;
  checkpoint_location_connected?: boolean | null;
  token_location_connected?: boolean | null;
  archived?: boolean;
  archive_bytes?: number;
  archive_connected?: boolean | null;
  /** Set when Continue needs `confirm_private` (`training/continue_confirmation.py`). */
  continue_confirmation?: { code: string; message: string } | null;
  id: string;
  kind: string;
  config: RunConfig;
  status: RunStatus;
  /** The last step reported. */
  step: number;
  total_steps: number;
  error: ErrorInfo | null;
  created_at: string;
  /** Steps with a saved checkpoint, in order. */
  checkpoints: number[];
  /** The latest evaluation's losses; null before the first evaluation. */
  last_train_loss: number | null;
  last_val_loss: number | null;
  /** Steps with a snapshot (the weights alone), in order. */
  snapshots?: number[];
  /** Every step that can be explored: checkpoints and snapshots together, in order. */
  steps_available?: number[];
  /** Local file sizes plus the recorded archive bytes; null when read without measuring. */
  disk_bytes?: number | null;
  /** For a run started from a guided experiment; null otherwise. */
  experiment?: RunExperimentTag | null;
  /** 1 for the next run to train; null unless queued. */
  queue_position?: number | null;
  /** Written when the run ends; null before, and for runs trained before the lab recorded hardware. */
  hardware_summary?: HardwareSummary | null;
  /** Something to know while the run trains (the disk running low); cleared when it next starts. */
  warning?: ErrorInfo | null;
  /** The lab that sent this run here over the fleet API (`fleet/received.py`), its name cleaned; null for a run made here. */
  sent_by?: { name: string } | null;
}

/** Which guided experiment a run belongs to, and its part in it: `training/runs.py` `RunInfo.experiment`. */
export interface RunExperimentTag {
  id: string;
  name: string;
  role: "baseline" | "variant";
}
