/**
 * The shapes the lab's server sends and accepts, field for field.
 *
 * The server (`server/modellab`) is the source of truth: each type names the Python
 * code it mirrors. Fields the server may send as null are typed `| null`; fields a
 * request may leave out are optional.
 */

import type { HubLessonEvent } from "../features/hubLesson/types";

// ---------------------------------------------------------------- errors

/** The body of every refused request: `errors.py` (`LabError`, and FastAPI's 422s as `invalid_request`). */
export interface ErrorBody {
  error: ErrorInfo;
}

/** What went wrong and what to do: a `LabError` as JSON. Also stored on failed tokenisers and runs. */
export interface ErrorInfo {
  code: ErrorCode | (string & {});
  message: string;
  hint: string | null;
  /** The error underneath, as it was raised, where the lab names a cause of its own (a run stopped for the disk). */
  detail?: string;
}

/** Every code the server can send. Unknown codes are still accepted as strings. */
export type ErrorCode =
  | "invalid_request"
  | "bad_host"
  | "bad_origin"
  | "device_unavailable"
  | "source_not_found"
  | "source_empty"
  | "source_contains_data"
  | "dataset_not_found"
  | "tokeniser_not_found"
  | "tokeniser_not_ready"
  | "tokeniser_unsupported"
  | "bad_tokeniser_type"
  | "bad_vocab_size"
  | "training_failed"
  | "training_interrupted"
  | "kind_not_found"
  | "run_not_found"
  | "checkpoint_not_found"
  | "run_in_progress"
  | "run_not_active"
  | "run_not_resumable"
  | "dataset_too_small"
  | "bad_config"
  | "loss_not_finite"
  | "out_of_memory"
  | "disk_low"
  | "empty_prompt"
  | "bad_prompt"
  | "bad_position"
  | "bad_layer"
  | "bad_token"
  | "bad_messages"
  | "not_a_generator"
  | "capture_unavailable"
  | "bad_ablation"
  | "generation_failed"
  | "excerpt_not_found"
  | "not_found"
  | "internal_error"
  | "checkpoint_unreadable"
  | "metrics_unreadable"
  | "run_unreadable"
  | "tokeniser_unreadable"
  | "dataset_unreadable"
  | "dataset_not_ready"
  | "queue_full"
  | "run_queued"
  | "needs_full_checkpoint"
  | "ability_unavailable"
  | "variant_tokeniser_needed"
  | "experiment_not_found"
  | "experiment_unreadable"
  | "bad_weight"
  | "too_many_steps"
  | "text_too_long"
  | "tokeniser_mismatch"
  | "neurons_building"
  | "neurons_not_built"
  | "neurons_failed"
  | "training_text_missing"
  | "model_not_finite"
  | "bad_neuron"
  | "bad_steps"
  | "bad_reference_step";

// ---------------------------------------------------------------- settings and the local chat API

/** The saved settings returned by GET and PUT /api/settings (settings.py). */
export interface LabSettings {
  archive_dir?: string | null;
  openai_api: boolean;
}

export interface PrivateModelWarning {
  code: "private_training_data";
  dataset_id: string;
  dataset_name: string;
  message: string;
}

/** Names served at GET /v1/models (openai/routes.py). */
export interface ChatApiModels {
  object: "list";
  data: { id: string; object: "model"; created: number; owned_by: string; privacy_warning?: PrivateModelWarning }[];
}

/** The lab's non-streamed POST /v1/chat/completions response (openai/routes.py). */
export interface ChatApiCompletion {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: [{ index: 0; message: { role: "assistant"; content: string }; logprobs: null; finish_reason: "stop" | "length" }];
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
}

// ---------------------------------------------------------------- shared

/** One token: `tokenisers/base.py` `Token`. */
export interface Token {
  id: number;
  text: string;
}

/** One possible next token: `model/sampling.py` `Candidate`. */
export interface Candidate {
  id: number;
  text: string;
  /** The raw score straight out of the model. */
  logit: number;
  /** Its probability (after temperature and top-k, in a generation step). */
  prob: number;
}

/** A trained model's shape: `kinds/base.py` `ArchInfo`. */
export interface ArchInfo {
  kind: string;
  n_layer: number;
  n_head: number;
  n_embd: number;
  block_size: number;
  vocab_size: number;
  parameters: number;
  /** The optional views this model offers: its kind's, less any its build rules out. */
  abilities: Ability[];
  /** Each of the kind's abilities this model does not offer, with why, as a sentence to show in its place. */
  unavailable: Partial<Record<Ability, string>>;
  /** Whether each block has an MLP (a GPT can be built without). */
  has_mlp: boolean;
  mlp_width?: number;
  has_causal_mask?: boolean;
  has_position_embeddings?: boolean;
}

/** The optional views a kind may offer: `kinds/base.py` `ABILITIES`. */
export type Ability = "surprise" | "components" | "neurons" | "timeline" | "walkthrough" | "one_step" | (string & {});

/** One turn of the generation loop: `model/sampling.py` `GenStep`. */
export interface GenStep {
  /** The sampling evidence retained by an opted-in local Chat reply. */
  sampling_evidence?: {
    point: number; lower: number; upper: number; sampled_id: number; forced: boolean; logit: number; base_prob: number; prob: number;
    /** Full-distribution probability outside the recorded candidate IDs, before and after settings. */
    base_omitted_mass?: number;
    omitted_mass?: number;
  };
  /** 0 for the first new token. */
  index: number;
  token: Token;
  /** The likeliest tokens, most likely first (up to 20). */
  candidates: Candidate[];
  ms: number;
  cache_used: boolean;
  /** Present when generation was asked to switch off parts, including a stopped stream. */
  ablated?: boolean;
  computed_positions: number;
  reused_positions: number;
}

// ---------------------------------------------------------------- system

export type Device = "mps" | "cuda" | "cpu";

/** `GET /api/system`: `app.py`. */
export interface SystemInfo {
  network: boolean;
  saved_source_protection?: boolean;
  access_token_required?: boolean;
  /** True when this request came from outside loopback with the sign-in cookie. */
  signed_in_with_cookie?: boolean;
  machine: string;
  roots: string[];
  version: string;
  cpu_count: number | null;
  /** `platform.system()`: "Darwin" on macOS, "Linux" in the Docker image (lab-9bu). */
  operating_system?: string;
  /** True when `compose.yaml` marked the lab as running in a container (`MODELLAB_CONTAINER=1`). */
  container?: boolean;
  memory_bytes: number;
  free_disk_bytes: number;
  activity: {
    active_run: string | null;
    queued: number;
    tasks?: number;
    downloads?: number;
    inspections?: { debugger: number; projections: number; token_frequencies: number; prompt: number; minilm?: number };
    busy?: boolean;
    unsettled_chat_jobs?: boolean;
  };
  device: Device;
  devices: Device[];
  torch_version: string;
  data_dir: string;
  /** CPU threads PyTorch may use: `MODELLAB_THREADS`, or half the CPUs. */
  threads: number;
}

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

// ---------------------------------------------------------------- tokenisers

export type TokeniserType = "char" | "word" | "bpe";
export type TokeniserStatus = "ready" | "training" | "failed";

/** `tokenisers/store.py` `TokeniserInfo`: `GET /api/tokenisers`, `GET /api/tokenisers/{id}`. */
export interface TokeniserInfo {
  id: string;
  type: TokeniserType | (string & {});
  dataset_id: string;
  vocab_size: number;
  status: TokeniserStatus;
  created_at: string;
  /** Why training failed, when the status is "failed". */
  error: ErrorInfo | null;
  has_fitting_input?: true;
  fitting_input_private?: true;
  /** The mark of a tokeniser a control lab sent to this machine (`tokenisers/received_mark.py`), or null. */
  received_from?: { controller: string; controller_name: string; at: string; tokeniser: string; train: string; validation: string } | null;
}

/** `POST /api/tokenisers`. `vocab_size` is for byte-pair and whole-word (1,024 if left out). */
export interface NewTokeniser {
  dataset_id: string;
  type: TokeniserType;
  vocab_size?: number | null;
}

/** One learned merge: `tokenisers/bpe.py` `Merge`. `GET /api/tokenisers/{id}/merges`. */
export interface Merge {
  index: number;
  left: Token;
  right: Token;
  new: Token;
  /** How often the pair occurred when it was chosen. */
  count: number;
}

/** `POST /api/tokenisers/{id}/encode` body. */
export interface EncodeRequest {
  text: string;
}

/** `POST /api/tokenisers/{id}/encode` response. `unknown` indexes into `tokens`. */
export interface EncodeResult {
  tokens: Token[];
  unknown: number[];
  /** Whole-word input spans in Unicode code points, with the end excluded. */
  spans?: { start: number; end: number }[];
}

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
    weight_update_measurement?: { before_copy_bytes: number; scratch_bytes: number };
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

// ---------------------------------------------------------------- guided experiments (training/experiments.py)

/** `[mean, lowest, highest]` over the three seeds measured. */
export type MeasuredSpread = [number, number, number];

/** How the variant was found to differ from the baseline: `scripts/calibrate_experiments.py` `check_holds`. */
export interface MeasuredCheck {
  metric: string;
  op: "ratio_above" | "ratio_below" | "diff_above" | "diff_below" | "variant_above" | "baseline_above" | "close" | (string & {});
  value: number;
}

/** What real runs of an experiment showed: `experiments._measured`. */
export interface Measured {
  summary: string;
  /** What was run: dataset, tokeniser and seeds. */
  settings: string;
  numbers: Record<string, { baseline: MeasuredSpread; variant: MeasuredSpread }>;
  /** The difference that held in every seed (all of a list), or null for none. */
  check: MeasuredCheck | MeasuredCheck[] | null;
}

/** One entry of `GET /api/experiments/catalogue`: `experiments.Experiment`. */
export interface CatalogueEntry {
  id: string;
  title: string;
  question: string;
  look_for: string;
  why: string;
  /** The screen and panel to compare the runs in. */
  where: string;
  /** Changes to the Tiny preset for each run. */
  base: RunConfig;
  variant: RunConfig;
  /** What the request must bring besides a dataset and tokeniser. */
  needs: ("variant_tokeniser" | (string & {}))[];
  measured: Measured | null;
}

/** `POST /api/experiments` body: `training/routes.py` `NewExperiment`. */
export interface NewExperiment {
  catalogue_id: string;
  dataset_id: string;
  tokeniser_id: string;
  /** The variant's tokeniser, for an experiment whose `needs` names one. */
  variant_tokeniser_id?: string | null;
  variant_location_id?: string | null;
  /** Changes applied to both runs (a number of steps, say). */
  overrides?: RunConfig;
}

/** An experiment started: `experiments.ExperimentStore.record`, with `runs` from `POST` and `GET /api/experiments/{id}`. */
export interface ExperimentRecord {
  id: string;
  catalogue_id: string;
  title: string;
  created_at: string;
  run_ids: string[];
  question: string;
  look_for: string;
  why: string;
  where: string;
  /** Those of its runs that still exist, baseline first. Left out by `GET /api/experiments`. */
  runs?: RunInfo[];
}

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
  weight_update_measure_s?: number;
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
export type TrainingPhase = "data" | "transfer" | "forward" | "backward" | "optimiser" | "evaluation" | "checkpoint" | "snapshot" | "other";
export interface RunPhaseRow {
  type: "run.phases";
  run_id: string;
  session: string;
  start_step: number;
  step: number;
  steps: number;
  seconds: Record<TrainingPhase, number>;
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

// ---------------------------------------------------------------- inspection

export type InspectPart = "embeddings" | "attention_row" | "attention_layer" | "layers" | "odds";

/** `POST /api/inspect` body: `inspect/routes.py` `InspectRequest`. */
export interface InspectRequest {
  run_id: string;
  /** Omit (or null) for the latest checkpoint. */
  step?: number | null;
  /** The prompt as text, or as token `ids` used as they are: exactly one of the two. */
  text?: string;
  ids?: number[];
  /** Omit (or null) for the last token. */
  position?: number | null;
  parts?: InspectPart[];
  layer?: number;
  head?: number;
  temperature?: number;
  top_k?: number | null;
  /** Parts of the model to switch off; omit for the whole model. */
  ablation?: AblationRequest;
}

/**
 * One part to switch off, as a request names it: `inspect/routes.py` `SwitchedOff`.
 * Layers and heads count from 0. A block is its heads, its attention bias and its MLP.
 */
export type SwitchedOff = { kind: "head"; layer: number; head: number } | { kind: "mlp"; layer: number } | { kind: "block"; layer: number };

/** What replaces a switched-off part: zeros, or its average output over the prompt. */
export type AblationMode = "zero" | "mean";

/** `inspect/routes.py` `AblationRequest`: at most 200 components. */
export interface AblationRequest {
  components: SwitchedOff[];
  mode: AblationMode;
}

/** One part as the server switched it off, blocks expanded: `model/edits.py` `Component`. */
export interface AppliedComponent {
  kind: "head" | "mlp" | "attn_bias";
  layer: number;
  head: number | null;
}

/** The ablation as the server understood it: `inspect/service.py` `switch_off`. */
export interface AblationEcho {
  mode: AblationMode;
  /** Each part once, in the order first named, blocks expanded into their heads, attention bias and MLP. */
  components: AppliedComponent[];
  count: number;
  /** In a sentence, what the mode puts in place of each part. */
  note: string;
}

/** `POST /api/inspect/attribution` body: `inspect/routes.py` `AttributionRequest`. */
export interface AttributionRequest {
  run_id: string;
  step?: number | null;
  text?: string;
  ids?: number[];
  /** Omit (or null) for the last token. */
  position?: number | null;
  /** The token id to split the score of; omit for the model's likeliest next token. */
  candidate?: number | null;
  compare?: boolean;
}

/** A part of the model as attribution names it: the embeddings, or one layer's head, attention bias or MLP. */
export interface AttributedComponent {
  kind: "embed" | "head" | "attn_bias" | "mlp";
  layer: number | null;
  head: number | null;
}

export interface Contribution {
  component: AttributedComponent;
  /** Its direct push on the candidate's score (logit). */
  logit: number;
  /** That push less the part's average push over the whole vocabulary: what changes probabilities. */
  logit_minus_mean: number;
}

/** One candidate's score split by part: `inspect/attribution.py` `_breakdown`. */
export interface AttributionBreakdown {
  candidate: Token;
  /** Its real score. */
  logit: number;
  prob: number;
  /** The contributions plus `bias`: equals `logit` to within rounding. */
  sum: number;
  /** The final layer norm's bias through the unembedding. */
  bias: number;
  contributions: Contribution[];
}

/** `POST /api/inspect/attribution` response: `inspect/attribution.py` `attribute`. */
export interface AttributionResult extends AttributionBreakdown {
  tokens: Token[];
  truncated: boolean;
  position: number;
  /** What these numbers leave out, in the server's words. */
  approximation: string;
  runner_up: AttributionBreakdown | null;
}

export interface InspectEmbeddings {
  /** (T, C) each. */
  token: number[][];
  /** Null for a model with no learned position table (it encodes position another way, or not at all). */
  position: number[][] | null;
  /** Token plus position; null with no position table, where the token vectors enter block 1 as they are. */
  sum: number[][] | null;
}

/** Where the final answer stands at one stage of the logit lens. */
export interface AnswerStage {
  /** 1 for the stage's top guess. */
  rank: number;
  prob: number;
}

export interface InspectLayers {
  /** (L + 1, T): the residual stream's length after the embeddings and after each block. */
  resid_norm: number[][];
  /** L + 1 lists of the top 5 guesses at the chosen position. */
  lens: Candidate[][];
  /** The model's final top token at the chosen position, and its rank and probability at each of the L + 1 stages. */
  answer: { token: Token; trace: AnswerStage[] };
}

export interface InspectOdds {
  /** The model's own probabilities. */
  raw: Candidate[];
  /** After temperature and top-k. */
  adjusted: Candidate[];
  /** With parts switched off: the whole model's own probabilities, to set beside `raw`. */
  baseline?: Candidate[];
}

/** `POST /api/inspect` response: `inspect/service.py` `inspect`. Parts are present only when asked for. */
export interface InspectResult {
  tokens: Token[];
  arch: ArchInfo;
  /** The prompt was longer than the context and was cut to its last tokens. */
  truncated: boolean;
  /** Indexes into `tokens` of the unknown token. */
  unknown: number[];
  position: number;
  embeddings?: InspectEmbeddings;
  /** (L, H, T): the chosen token's attention in every head of every layer. */
  attention_row?: number[][][];
  /** (T, T): one head's whole pattern. */
  attention_layer?: number[][];
  layers?: InspectLayers;
  odds?: InspectOdds;
  /** With parts switched off: what was switched off, as the server applied it. */
  ablation?: AblationEcho;
}

/** `GET /api/runs/{id}/vocab-map?step=`: one point per token. */
export interface VocabPoint {
  id: number;
  text: string;
  x: number;
  y: number;
}

/** `POST /api/runs/{id}/neighbours` body. `k` above 50 is cut to 50. */
export interface NeighboursRequest {
  step?: number | null;
  token_id: number;
  k?: number;
}

/** `POST /api/runs/{id}/neighbours` response row, most similar first. */
export interface Neighbour {
  id: number;
  text: string;
  /** Cosine similarity, from -1 to 1. */
  similarity: number;
}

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

// ---------------------------------------------------------------- one step (training/one_step.py)

/** Which weight's update to write out: the one with the largest gradient, or a parameter's name and an index into it. */
export type OneStepWeight = "largest" | { parameter: string; index: number[] };

/** `POST /api/runs/{id}/one-step` body: `training/routes.py` `OneStep`. */
export interface OneStepRequest {
  /** A full checkpoint's step; null for the fresh weights a new run starts from. */
  step: number | null;
  /** null: the batches the run itself would draw next; a number: step k's batch from a generator seeded `seed + k`. */
  seed: number | null;
  /** How many steps to take, 1 to 20; the last is reported in full. */
  steps: number;
  weight: OneStepWeight;
}

/** One window of the batch: the inputs, and the targets one token further on. */
export interface OneStepWindow {
  inputs: Token[];
  targets: Token[];
}

/** One parameter tensor's gradient, before clipping. */
export interface OneStepLayer {
  name: string;
  grad_norm: number | null;
  /** Said of the token table when the output projection shares it. */
  note: string | null;
}

/** One line of the written-out sum, as the server words it. */
export interface OneStepLine {
  label: string;
  expression: string;
  value: number;
}

/** AdamW's update of one weight at the step reported: `one_step.py` `_update`. */
export interface OneStepUpdate {
  parameter: string;
  index: number[];
  value: number;
  grad: number;
  grad_after_clip: number;
  m_before: number;
  v_before: number;
  m: number;
  v: number;
  m_hat: number;
  v_hat: number;
  beta1: number;
  beta2: number;
  eps: number;
  /** How many updates the weight has had, this one included. */
  t: number;
  lr: number;
  weight_decay: number;
  decayed: boolean;
  step_size: number;
  new_value: number;
  arithmetic: OneStepLine[];
}

/** The loss on one step's batch before and after its update, measured with dropout off. */
export interface OneStepLosses {
  loss_before: number;
  loss_after: number;
}

export interface OneStepParameter {
  name: string;
  shape: number[];
  decayed: boolean;
}

/** `POST /api/runs/{id}/one-step`: `one_step.py` `one_step`. */
export interface OneStepResult {
  run_id: string;
  from_step: number | null;
  /** The reported step's number in the run. */
  step: number;
  seed: number | null;
  steps: number;
  dropout: number;
  /** False when a training run may have drawn from the same random generator meanwhile (dropout only). */
  deterministic: boolean;
  note: string | null;
  batch_size: number;
  parameters: OneStepParameter[];
  /** Up to four windows of the batch. */
  batch: OneStepWindow[];
  forward: { loss: number; per_position: number[][] };
  backward: { layers: OneStepLayer[]; total_norm: number; clip_at: number; clipped: boolean };
  update: OneStepUpdate;
  after: OneStepLosses;
  history: OneStepLosses[];
}

// ---------------------------------------------------------------- source excerpts

/** `GET /api/source` row. */
export interface ExcerptSummary {
  name: string;
  file: string;
  title: string;
}

/** `GET /api/source/{name}`. */
export interface Excerpt {
  name: string;
  /** Relative to the repository root. */
  file: string;
  /** 1-based line of the first line of `code`. */
  start_line: number;
  /** Actual 1-based file lines when another excerpt boundary interrupts this region. */
  line_numbers?: number[];
  code: string;
}

/** Every excerpt name the server has (`source/excerpts.py` `TITLES`). */
export type ExcerptName =
  | "ngram_fit"
  | "ngram_probability"
  | "ngram_score"
  | "classic_table"
  | "classic_logistic"
  | "classic_split"
  | "classic_tree"
  | "classic_boosting"
  | "classic_kmeans"
  | "classic_linear"
  | "lora_layer"
  | "lora_merge"
  | "weight_average"
  | "quantise_affine"
  | "classic_ngram_word_start"
  | "storage_speed"
  | "archive_run"
  | "download_plan"
  | "dataset_reader"
  | "parquet_table_reader"
  | "notes_snapshot_entry"
  | "notes_snapshot_diff"
  | "one_format_rows"
  | "dataset_record"
  | "dataset_split"
  | "char_tokeniser"
  | "word_tokeniser"
  | "bpe_train"
  | "bpe_encode"
  | "embeddings"
  | "attention"
  | "mlp"
  | "block"
  | "unembed"
  | "loss"
  | "temperature"
  | "top_k"
  | "sample"
  | "kv_cache"
  | "generate_loop"
  | "chat_context"
  | "get_batch"
  | "optimiser"
  | "training_step"
  | "lr_schedule"
  | "evaluate"
  | "timeline_align"
  | "hardware_sample"
  | "thinking_template"
  | "thinking_run"
  | "steps_text"
  | "steps_train"
  | "steps_run"
  | "learn_lookup_arms"
  | "outpost_byte_table"
  | "outpost_bpe"
  | "outpost_template"
  | "outpost_context_count"
  | "outpost_judge"
  | "outpost_replay"
  | "agents_calculator"
  | "agents_host_check"
  | "agents_check"
  | "agents_chat_call"
  | "agents_run_call"
  | "agents_tool_loop"
  | "agents_react"
  | "agents_team"
  | "agents_context"
  | "browser_act"
  | "browser_step"
  | "browser_loop"
  | "browser_check"
  | "browser_approval"
  | "workflows_chain"
  | "workflows_route"
  | "workflows_parallel"
  | "workflows_evaluator"
  | "workflows_approval"
  | "durable_journal"
  | "durable_call"
  | "durable_effect"
  | "durable_resume";

/** `POST /api/inspect/trace` body: `inspect/routes.py` `TraceRequest`. */
export interface TraceRequest {
  run_id: string;
  step?: number | null;
  /** The prompt, as text or as token ids (exactly one). */
  text?: string;
  ids?: number[];
  /** None: the last token. */
  position?: number | null;
  /** The head the attention steps show. */
  head?: number;
}

/** One input or output of a walkthrough step, for the chosen token: `inspect/trace.py` `Value`. */
export interface StepValue {
  name: string;
  /** The whole value's shape, even where `values` holds only part of it. */
  shape: number[];
  kind: "vector" | "matrix" | "scalar";
  /**
   * A vector's numbers, a matrix's rows (at most 64 around the row in use, and the
   * first 64 columns), or a scalar as one number. Rounded to 4 places; a score masked
   * to minus infinity is null.
   */
  values: (number | null)[] | (number | null)[][];
  /** For a matrix, the index among the rows shown of the row in use. */
  row: number | null;
  /** What each entry (or, for a matrix, each row shown) is. */
  labels: string[] | null;
}

/** The operations of the forward pass, as `inspect/trace.py` names them. */
export type TraceStepId =
  | "tok_emb"
  | "pos_emb"
  | "add_emb"
  | "ln1"
  | "qkv"
  | "scores"
  | "mask"
  | "softmax"
  | "mix"
  | "proj"
  | "add_attn"
  | "replace_attn"
  | "ln2"
  | "mlp_up"
  | "gelu"
  | "mlp_down"
  | "add_mlp"
  | "replace_mlp"
  | "ln_f"
  | "unembed"
  | "softmax_out";

/** One operation of the forward pass, for the chosen token: `inspect/trace.py` `TraceStep`. */
export interface TraceStep {
  id: TraceStepId;
  title: string;
  /** In the code's own names. */
  formula: string;
  /** The block (0-based), for a step inside one. */
  layer: number | null;
  /** The head, for an attention step that is per head. */
  head: number | null;
  /** The excerpt holding the line that does it. */
  excerpt: ExcerptName;
  /** That line, 1-based in the excerpt's file (as the excerpt's `start_line` is). */
  line: number;
  inputs: StepValue[];
  output: StepValue;
  /** What just happened, in this prompt's numbers. */
  note: string;
}

/** `POST /api/inspect/trace` response: `inspect/trace.py` `walkthrough`. */
export interface TraceResult {
  tokens: Token[];
  position: number;
  steps: TraceStep[];
  /** The prompt was longer than the context and was cut to its last tokens. */
  truncated: boolean;
}

// ---------------------------------------------------------------- surprise

/** `POST /api/inspect/surprise` body: `inspect/routes.py` `SurpriseRequest`. */
export interface SurpriseRequest {
  run_id: string;
  step?: number | null;
  /** The text, as text or as token ids (exactly one). */
  text?: string;
  ids?: number[];
  /** The checkpoint to compare with: `run2` (left out for the same run) at `step2` (left out for its latest). */
  step2?: number | null;
  run2?: string | null;
}

/** One token's surprise: `inspect/surprise.py` `surprise`. The first token has nothing to predict it from, so null for all but `token` and `context`. */
export interface SurpriseToken {
  token: Token;
  /** −ln of `prob`, in nats, to 4 places. */
  loss: number | null;
  /** The probability the model gave this token, to 6 significant figures. */
  prob: number | null;
  /** Where this token came in the model's list of guesses (1 for its top guess). */
  rank: number | null;
  /** The model's top guess. */
  expected: Token | null;
  /** How many tokens before this one the model saw. */
  context: number;
}

/** `POST /api/inspect/surprise` response: `inspect/surprise.py` `score_text`. */
export interface SurpriseResult {
  tokens: SurpriseToken[];
  /** The indexes of the tokeniser's unknown token. */
  unknown: number[];
  mean_loss: number | null;
  /** e to the mean loss. */
  perplexity: number | null;
  /** ln V: the loss of a guess spread evenly over the vocabulary. */
  uniform_loss: number;
  /** How many windows of the context the text was read in. */
  windows: number;
  stride: number;
  /** Always false: the whole text is read, in windows. */
  truncated: boolean;
  /** The second checkpoint's surprise on the same tokens, or null with no comparison. */
  second: SurpriseToken[] | null;
  second_mean_loss: number | null;
  second_windows: number | null;
  second_stride: number | null;
  /** How the two were checked to read the same tokens: by tokeniser, or only by vocabulary size. */
  second_compared_by: "tokeniser" | "vocab_size" | null;
  /** Whether the two models have the same context, so read the text in the same windows. */
  same_windows: boolean | null;
  /** The second's mean loss less the first's. */
  difference_mean: number | null;
}

// ---------------------------------------------------------------- neurons

/** `GET /api/runs/{id}/neurons/status`, and the answer to a build: `inspect/neurons.py` `status`. */
export interface NeuronsStatus {
  state: "none" | "building" | "stopping" | "ready";
  /** While building: making the training text into token ids (`done`/`total` in characters), then reading windows. */
  phase: "preparing" | "scanning" | null;
  done: number;
  total: number;
  /** How many windows the index reads (known once the text is sampled). */
  windows: number;
  /** Why the last build of this step failed, if it did. */
  error: ErrorInfo | null;
  /** Once ready: each passage's length, the model's context, and a sentence when the passages are shorter. */
  window_tokens: number | null;
  context: number | null;
  window_note: string | null;
}

export interface NeuronLayer {
  run_id: string;
  step: number;
  layer: number;
  tokens: number;
  neurons: { neuron: number; fires: number; firing_rate: number }[];
}

export interface SplitSample {
  dataset_id: string;
  split: "train" | "val";
  text: string;
  truncated: boolean;
}

/** One signed token-score projection per unit of activation. */
export interface NeuronEffect {
  id: number;
  text: string;
  logit: number;
}

/** One passage that makes a neuron fire: a window of the training text. */
export interface NeuronExample {
  tokens: Token[];
  /** Where in the window it fired most. */
  position: number;
  /** The stored 32-bit peak rounded for display. */
  activation: number;
  /** Its activation at every position of the window (stored as described by `precision`, with a separate peak). */
  activations: number[];
}

/** `GET /api/runs/{id}/neurons`: `inspect/neurons.py` `neuron`. */
export interface NeuronResult {
  layer: number;
  neuron: number;
  step: number;
  /** The fraction of every position read where its activation was above 0. */
  firing_rate: number;
  never_fired: boolean;
  windows: number;
  window_tokens: number | null;
  context: number | null;
  window_note: string | null;
  precision: "half" | "mixed";
  examples: NeuronExample[];
  raises: NeuronEffect[];
  lowers: NeuronEffect[];
  effect_note: string;
}

/** `POST /api/runs/{id}/neurons/active` body: `inspect/routes.py` `ActiveNeuronsRequest`. */
export interface ActiveNeuronsRequest {
  step?: number | null;
  text?: string;
  ids?: number[];
  position?: number | null;
  layer: number;
}

/** `POST /api/runs/{id}/neurons/active` response: `inspect/neurons.py` `active`. */
export interface ActiveNeurons {
  tokens: Token[];
  position: number;
  layer: number;
  step: number;
  /** Whether the index is built (else no firing rates). */
  built: boolean;
  /** Most active first. */
  neurons: { neuron: number; activation: number; firing_rate: number | null }[];
}

// ---------------------------------------------------------------- the timeline (inspect/timeline.py)

/**
 * What every timeline response says about the steps: those the whole timeline covers
 * (`all_steps`, at most 60, thinned evenly), those this response answers (`steps`, at
 * most 12), those it could not open (`missing`), and of those, the ones whose file was
 * there but could not be read (`unreadable`).
 */
export interface TimelineSteps {
  steps: number[];
  all_steps: number[];
  missing: number[];
  unreadable: number[];
}

/** `POST /api/runs/{id}/timeline/attention` body: `inspect/routes.py` `TimelineAttentionRequest`. */
export interface TimelineAttentionRequest {
  text?: string;
  ids?: number[];
  /** null: the last token. */
  position?: number | null;
  layer: number;
  head: number;
  /** At most 12; null for the timeline's first 12. */
  steps?: number[] | null;
}

/** `POST /api/runs/{id}/timeline/attention` response: `inspect/timeline.py` `attention`. */
export interface TimelineAttention extends TimelineSteps {
  tokens: Token[];
  position: number;
  truncated: boolean;
  unknown: number[];
  layer: number;
  head: number;
  /** rows[k] (T,): token `position` looking at each token at `steps[k]`; summing to 1. */
  rows: number[][];
  /** Each row's entropy in nats. */
  entropy: number[];
  /** The number of positions included in the attention reference. */
  visible_positions: number;
  /** Natural log of visible_positions. */
  uniform_entropy: number;
}

/** `GET /api/runs/{id}/timeline/vocab-map?steps=&reference_step=` response: `inspect/timeline.py` `vocab_map`. */
export interface TimelineVocabMap extends TimelineSteps {
  /** frames[k]: one point per token of `tokens`, at `steps[k]`, turned to match the reference step's map. */
  frames: { id: number; x: number; y: number }[][];
  /** The share of each step's embeddings' spread its two axes show together. */
  explained: number[];
  /** |X R - Ref|^2 / |Ref|^2: 0 is a perfect match; null when the reference has no spread. */
  fit: (number | null)[];
  tokens: Token[];
  shown: number;
  of: number;
  chosen_by: "all" | "first";
  reference_step: number;
}

/** `POST /api/runs/{id}/timeline/surprise` body: `inspect/routes.py` `TimelineSurpriseRequest`. */
export interface TimelineSurpriseRequest {
  text?: string;
  ids?: number[];
  steps?: number[] | null;
}

/** `POST /api/runs/{id}/timeline/surprise` response: `inspect/timeline.py` `surprise`. */
export interface TimelineSurprise extends TimelineSteps {
  tokens: Token[];
  unknown: number[];
  /** ln V. */
  uniform_loss: number;
  mean_loss: (number | null)[];
  /** losses[k][i]: token i's loss at `steps[k]`; null for the first token. */
  losses: (number | null)[][];
}

/** `POST /api/runs/{id}/timeline/chances` body: `inspect/routes.py` `TimelineChancesRequest`. */
export interface TimelineChancesRequest {
  text?: string;
  ids?: number[];
  /** null: the last token. */
  position?: number | null;
  /** null: the likeliest five at the first step answered. */
  candidates?: number[] | null;
  steps?: number[] | null;
}

/** `POST /api/runs/{id}/timeline/chances` response: `inspect/timeline.py` `chances`. */
export interface TimelineChances extends TimelineSteps {
  tokens: Token[];
  position: number;
  truncated: boolean;
  unknown: number[];
  candidates: number[];
  candidate_tokens: Token[];
  /** chances[k][c]: candidate c's chance at `steps[k]`, after a softmax over the whole vocabulary. */
  chances: number[][];
  /** others[k]: every other token's share at `steps[k]`. */
  others: number[];
}

/** `snippets/templates.py` `TEMPLATES`: the "Reproduce this in Python" programs, one per kind of panel. */
export type SnippetName =
  | "tokens"
  | "embeddings"
  | "neighbours"
  | "vocab_map"
  | "attention_row"
  | "attention_grid"
  | "logit_lens"
  | "odds"
  | "ablation"
  | "attribution"
  | "surprise"
  | "neuron"
  | "neuron_calculation"
  | "trace_step"
  | "generate"
  | "one_step"
  | "loss_curve"
  | "timeline"
  | "timeline_map"
  | "saved_sample";

/**
 * `POST /api/snippets/{name}` body: `snippets/routes.py` `SnippetRequest`, a panel's
 * current state. Only the fields a snippet uses matter to it; unknown fields are refused.
 */
export interface SnippetRequest {
  run_id: string;
  /** Omit (or null) for the latest; for `one_step`, 0 or null is the fresh weights. */
  step?: number | null;
  /** The prompt, as text or as token ids (exactly one), except for `one_step` and `loss_curve`. */
  text?: string;
  ids?: number[];
  /** Omit (or null) for the last token. */
  position?: number | null;
  layer?: number;
  head?: number;
  temperature?: number;
  top_k?: number | null;
  /** Attribution's candidate; null for the likeliest. */
  candidate?: number | null;
  measure?: "logit" | "logit_minus_mean";
  selected?: number | null;
  run2?: string;
  step2?: number | null;
  ablation?: AblationRequest;
  seed?: number | null;
  /** The Walkthrough's step. */
  operation?: TraceStepId;
  neuron?: number | null;
  /** How many tokens Step through wrote. */
  new_tokens?: number;
  /** Whether the first draw actually used the cache. A sliding context drops it thereafter. */
  use_cache?: boolean;
  /** The fixed reference returned for this timeline map. */
  reference_step?: number;
  /** Step through's forced tokens: step index -> token id. */
  forced?: Record<number, number>;
  /** How many steps One step took. */
  train_steps?: number;
  weight?: { parameter: string; index: number[] };
  /** The timeline's steps (at most 12). */
  steps?: number[];
}

/** `POST /api/snippets/{name}` response. */
export interface Snippet {
  name: SnippetName;
  /** The program: run it in the repository's `server` folder with `uv run python`. */
  code: string;
  /** What it prints, in a sentence. */
  expects: string;
}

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
