import { api, ApiError } from "../../../api/client";
import type { TokeniserType } from "../../../api/types";
import type { MicroscopeSelection } from "../selection";

export type Probe = Readonly<{
  name: string; row: number; column: number; rows: number; columns: number;
  batch_row: number; position: number; layer: number; head: number;
}>;

type Values = readonly number[];
type Rows = readonly Values[];
type RecordedSource = Readonly<{ run_id: string; step: number; revision: string; format: "checkpoint" }>;
type Sampling = "random" | "epochs";
export type Prediction = Readonly<{ logits: Values; probabilities: Values; target: number; target_probability: number }>;
export type Moment = Readonly<{ step: number; first: Values; second: Values }>;

export type CaptureRecord = Readonly<{
  version: 1;
  chosen_window?: { version: 1; start: number; width: number };
  arithmetic?: {
    query: Values; keys: Rows; values: Rows; dot_products: Values; scaled_scores: Values;
    excluded: readonly boolean[]; probabilities: Values; used_weights: Values; mixed_values: Values;
    mlp: { inputs: Values; weights: Values; bias: number; before_gelu: number; after_gelu: number } | null;
  };
  source: RecordedSource;
  vocabulary: Readonly<{ id: string; type: TokeniserType; sha256: string }>;
  build: Readonly<{
    vocab_size: number; n_layer: number; n_head: number; n_embd: number; block_size: number; dropout: number;
    use_position: boolean; use_causal_mask: boolean; use_residual: boolean; use_layer_norm: boolean;
    use_mlp: boolean; tie_weights: boolean;
  }>;
  training: Readonly<{
    seed: string; batch_size: number; steps: number; learning_rate: number; weight_decay: number;
    warmup_steps: number; grad_clip: number; sampling: Sampling;
  }>;
  device: "cpu";
  torch_version: string;
  intraop_threads: number;
  interop_threads: number;
  state_policy: "saved_cpu_dropout_rng" | "dropout_disabled";
  update: number;
  probe: Probe;
  window: Readonly<{
    name: string; canonical_name: string; aliases: readonly string[]; shape: Values; dtype: "float32"; order: "row-major";
    row: number; column: number; rows: number; columns: number;
  }>;
  prepare: Readonly<{
    batch: Readonly<{
      sampling: Sampling; epoch: number | null; stream_tokens: number; ids_sha256: string;
      starts: Values; inputs: Rows; targets: Rows;
    }>;
    tokens: readonly [number, number]; displayed_row: number; piece_ids: Values; pieces: readonly string[];
    decoded_input_and_final_target: string;
  }>;
  embedding: Readonly<{
    token_id: number; feature_start: 0; token_values: Values; position_values: Values | null;
    before_dropout: Values; after_dropout: Values;
  }>;
  forward: Readonly<{
    feature_start: 0; key_start: number; residual_in: Values; residual_out: Values;
    attention_before_dropout: Values; attention_after_dropout: Values;
  }>;
  prediction: Prediction;
  loss: Readonly<{ mean_nats: number; positions: number; per_position: Rows }>;
  gradient: Readonly<{ norm_before: number; limit: number; clipped: boolean; scale: number; before: Values | null; after: Values | null }>;
  optimiser: Readonly<{
    betas: readonly [number, number]; epsilon: number; weight_decay: number; learning_rate: number; before: Moment | null; after: Moment | null;
    arithmetic: Readonly<{
      first_bias_corrected: number; second_bias_corrected: number; decayed_term: number;
      adaptive_term: number; formula_value: number; actual_value: number;
    }> | null;
  }>;
  weights: Readonly<{ before: Values; after: Values; delta: Values; changed_cells: number; maximum_absolute_change: number }>;
  evaluation: Readonly<{ mode: "evaluation_after"; prediction: Prediction; mean_nats: number }>;
}>;

export type CapturedStep = Readonly<{ record: CaptureRecord; checksum: string }>;
export type WorkingPhase = "preparing" | "running" | "verifying";
type CaptureStatus = Readonly<{
  token: string; phase: WorkingPhase | "ready" | "failed" | "cancelled";
  error?: { code: string; message: string; hint?: string } | null;
  capture?: CapturedStep | null;
}>;

const base = "/api/model-debugger";

function requestSource({ runId, step, revision, format, confirmPrivate }: MicroscopeSelection) {
  return { run_id: runId, step, expected_revision: revision, format, confirm_private: confirmPrivate };
}

function invalidReply() {
  return new ApiError({ status: 409, code: "debugger_reply_mismatch",
    message: "The training capture does not match this saved selection.", hint: "Reopen the saved state and try again." });
}

async function send(operation: "start" | "start-window" | "status" | "cancel", body: object, signal: AbortSignal) {
  const raw = await api.postJsonText(`${base}/${operation}`, body, { signal, cache: "no-store" });
  signal.throwIfAborted();
  const status = JSON.parse(raw) as CaptureStatus;
  if (!/^[A-Za-z0-9_-]{32}$/.test(status.token)) throw invalidReply();
  return status;
}

export function startCapture(source: MicroscopeSelection, probe: Probe, lesson?: { arithmetic: boolean; window?: { version: 1; start: number; width: number } }) {
  return send(lesson?.window ? "start-window" : "start", { source: requestSource(source), probe,
    ...(lesson && { include_arithmetic: lesson.arithmetic }), ...(lesson?.window && { chosen_window: lesson.window }) }, AbortSignal.timeout(8000));
}

export async function readCapture(source: MicroscopeSelection, token: string, probe: Probe, signal: AbortSignal) {
  const status = await send("status", { source: requestSource(source), token }, AbortSignal.any([signal, AbortSignal.timeout(8000)]));
  if (status.token !== token) throw invalidReply();
  if (status.phase === "failed" && status.error) throw new ApiError({ status: 409, ...status.error });
  if (status.phase === "ready") {
    const capture = status.capture;
    const saved = capture?.record.source;
    if (!capture || capture.record.version !== 1 || !/^[a-f0-9]{64}$/.test(capture.checksum) ||
        saved?.run_id !== source.runId || saved.step !== source.step || saved.revision !== source.revision ||
        !(Object.keys(probe) as (keyof Probe)[]).every(key => capture.record.probe[key] === probe[key])) {
      throw invalidReply();
    }
    return { phase: status.phase, capture } as const;
  }
  if (status.phase === "preparing" || status.phase === "running" || status.phase === "verifying" || status.phase === "cancelled") {
    return { phase: status.phase } as const;
  }
  throw invalidReply();
}

export function cancelCapture(source: MicroscopeSelection, token: string) {
  return send("cancel", { source: requestSource(source), token }, AbortSignal.timeout(5000));
}
