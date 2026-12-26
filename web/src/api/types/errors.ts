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
