import type { Token } from "./shared";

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
  | "durable_resume"
  | "code_mode_walk"
  | "code_mode_loop"
  | "mcp_handle"
  | "mcp_records_projection"
  | "actor_turn_effect"
  | "actor_wake"
  | "edge_variants"
  | "edge_ladder"
  | "patch_hooks"
  | "restored_share"
  | "pair_checks"
  | "distil_funnel"
  | "distil_read_labels"
  | "distil_soft_loss"
  | "linear_probe";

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
