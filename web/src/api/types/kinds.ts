import type { SamplingPlan } from "./hardware";
import type { RunConfig } from "./runs";
import type { Ability } from "./shared";
import type { Device } from "./system";

// ---------------------------------------------------------------- kinds

/**
 * "switch" is true or false, with `removes`, `group`, `look_for` and `why` (the GPT's
 * break-it switches). A type the form has no control for yet is not shown:
 * `features/train/form.ts`.
 */
export type FieldType = "int" | "float" | "text" | "choice" | "switch" | (string & {});

/** One setting of a kind's form: `kinds/gpt_kind.py` `_field`. */
export interface SettingField {
  name: string;
  label: string;
  type: FieldType;
  default: number | string | null;
  min: number | null;
  max: number | null;
  help: string;
  /** What goes wrong set too low and too high; a "switch" has `look_for` and `why` instead. */
  too_low?: string;
  too_high?: string;
  /** For a "choice" field. */
  choices?: string[];
  /** For a "switch": true when switching it on removes a part, so the value sent is false. */
  removes?: boolean;
  /** The heading the form shows the field under ("Break it"). */
  group?: string;
  /** For a "switch": what happened when it was measured on real runs, and why. */
  look_for?: string;
  why?: string;
}

/** A preset: values for some of the fields (for the GPT, the shape and learning rate). */
export type Preset = Record<string, number | string>;

export interface KindSettings {
  presets: Record<string, Preset>;
  fields: SettingField[];
  architecture?: { n_layer: number; n_head: number; n_embd: number; block_size: number; mlp_width: number };
}

export type Capability = "generate" | (string & {});
export type ExplorePanel = "tokens" | "embeddings" | "attention" | "layers" | "odds" | "step" | "compare";

/** `GET /api/kinds`: `kinds/routes.py`. */
export interface KindInfo {
  id: string;
  name: string;
  capabilities: Capability[];
  explore_panels: (ExplorePanel | (string & {}))[];
  /** The optional views the kind can offer at best; a loaded model lists the ones its build allows. */
  abilities: Ability[];
  settings: KindSettings;
}

/** What a kind's run will write: `kinds/gpt_kind.py` `GPTKind.disk_estimate`. Metrics are left out. */
export interface DiskEstimate {
  checkpoint_bytes: number;
  snapshot_bytes: number;
  total_bytes: number;
  checkpoints: number;
  snapshots: number;
  bytes_per_checkpoint?: number;
}

/** `POST /api/kinds/{id}/estimate` body: the settings of a run not started yet. */
export interface EstimateRequest {
  config: RunConfig;
}

/** Named FP32 arrays for a proposed model. Peak memory and saved files are separate. */
export interface MemoryEstimate {
  weights: { dtype: "float32"; bytes: number };
  training: {
    device: Device;
    gradient_bytes: number;
    adamw_moment_bytes: number;
    core_tensor_bytes: number;
    batch_ids_bytes: number | null;
    /** On MPS also the group sums copied to the CPU and the MPS allocator's allowance (`weight_updates.py` `weight_update_bytes`). */
    weight_update_measurement?: { before_copy_bytes: number; scratch_bytes: number; host_scratch_bytes?: number;
      allocator_allowance_bytes?: number };
    notes: ("activations_and_workspace_excluded" | "rollback_working_copies_excluded")[];
  };
  inference: {
    device: "cpu";
    weight_bytes: number;
    kv_cache?: {
      bytes_per_context_token: number;
      max_context_tokens: number;
      max_payload_bytes_per_sequence: number;
    };
  };
}

/**
 * The estimate of a GPT run's peak memory while training (`kinds/memory.py`
 * `gpt_training_peak`), on the device this lab would train it on, exactly as a machine
 * checks a sent run (`fleet/run_limits.py` `training_peak`). Bytes throughout.
 */
export interface TrainingPeak {
  device: Device;
  /** Weights, gradients and AdamW's two moments. */
  arrays: number;
  batch_ids: number;
  attention: number;
  streams: number;
  logits: number;
  /** The weight update measurement's arrays, when it is on. */
  extra: number;
  counted: number;
  /** `counted` with a quarter added for what PyTorch's allocators hold. */
  counted_with_margin: number;
  working_space: number;
  /** 1 GiB when the run trains on MPS, else 0. */
  mps_blocks: number;
  /** The weight update measurement's MPS allocator allowance, added after the margin; 0 otherwise. Absent from older replies. */
  extra_allowance?: number;
  total: number;
  /** This machine's whole memory, as `hello` reports it. */
  machine_memory_bytes: number;
}

/** `POST /api/kinds/{id}/estimate`: `kinds/routes.py` `estimate`. Null where the kind cannot say, or no tokeniser is known yet. */
export interface KindEstimate {
  parameters: number | null;
  /** The device the run will compute on: "auto" worked out for this size. */
  device: Device;
  disk: DiskEstimate | null;
  memory?: MemoryEstimate | null;
  /** A GPT's estimated peak memory while training; null with `memory`, and for other kinds. */
  training_peak?: TrainingPeak | null;
  /** What the steps come to against the training text; null without a dataset and tokeniser (`kinds/routes.py`). */
  data?: SamplingPlan | null;
  vocab_size?: number | null;
  embedding_input_evidence?: EmbeddingInputEvidence | null;
}

export type EmbeddingSplit = "train" | "validation" | "final";

export interface EmbeddingInputEvidence {
  version: 1;
  bundle_id: string;
  corpus_id: string;
  corpus_label: string;
  private: boolean;
  source_kind: "authored" | "local" | "outpost_docs";
  source_revision: string | null;
  bundle_sha256: string;
  judgements_sha256: string;
  eligible_training_queries: number;
  used_training_passages: number;
  vocab_size: number;
  tokeniser_sha256: string;
  fit_sha256: string;
  encodings_sha256: string;
  candidates_sha256: string;
  train_manifest_sha256: string;
  splits: Record<EmbeddingSplit, {
    families: number; passages: number; queries: number; judgements: number; inventory_sha256: string; evidence_sha256: string;
  }>;
}
