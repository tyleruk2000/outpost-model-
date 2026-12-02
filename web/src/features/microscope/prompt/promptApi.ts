import { api, ApiError } from "../../../api/client";
import type { TokeniserType } from "../../../api/types";
import type { MicroscopeSelection, MicroscopeSelectionPair } from "../selection";

export type PromptInput = { kind: "text"; text: string } | {
  kind: "ids"; ids: readonly number[]; tokeniser_sha256: string; supplied_window?: { first: number; total: number };
};
export type PromptView = { kind: "prediction" } | { kind: "attention"; layer: number; head: number } | {
  kind: "activations"; layer: number; feature_start?: number; feature_count?: number;
};
export interface PromptRequest {
  input: PromptInput;
  position: number | null;
  window_policy: "require_fit" | "take_suffix";
  view: PromptView;
}

export interface PromptSource {
  run_id: string;
  step: number;
  revision: string;
  format: "snapshot" | "checkpoint";
  architecture: PromptBuild;
  tokeniser: { id: string; type: TokeniserType; sha256: string };
}

export interface PromptBuild {
  n_layer: number;
  n_head: number;
  n_embd: number;
  block_size: number;
  vocab_size: number;
  dropout: number;
  use_position: boolean;
  use_causal_mask: boolean;
  use_residual: boolean;
  use_layer_norm: boolean;
  use_mlp: boolean;
  tie_weights: boolean;
}

export interface Piece {
  id: number;
  text: string;
  kind: "piece" | "unknown" | "partial_utf8";
  bytes_hex: string | null;
}
export interface RetainedInput {
  kind: "text" | "ids";
  ids: number[];
  pieces: Piece[];
  first: number;
  total: number;
  position: number;
  absolute_position: number;
  inspector_crop: number;
}

interface EmbeddingEvidence {
  token: number[];
  position: number[] | null;
  combined: number[];
}
export interface PredictionEvidence {
  kind: "prediction";
  logits: number[];
  probabilities: number[];
  top: Piece[];
}
export interface AttentionEvidence {
  kind: "attention";
  layer: number;
  head: number;
  weights: number[][];
  row_sums: number[];
  visible_counts: number[] | null;
}
export interface ActivationVector {
  shape: [number];
  first: number;
  values: number[];
  histogram: { edges: number[]; counts: number[] };
}
export interface ActivationEvidence {
  kind: "activations";
  layer: number;
  blocks: ActivationVector[];
  sites: Record<string, ActivationVector>;
  final_stream: ActivationVector;
  projection_input: ActivationVector;
}
export interface EvidenceArm {
  source: PromptSource;
  embedding: EmbeddingEvidence;
  evidence: PredictionEvidence | AttentionEvidence | ActivationEvidence;
}
export interface PromptObservation {
  version: 1;
  mode: "cpu_eval_uncached";
  dtype: "float32";
  input: RetainedInput;
  primary: EvidenceArm;
  comparison: EvidenceArm | null;
  candidates: {
    ids: number[];
    pieces: Piece[];
    primary_omitted_mass: number;
    comparison_omitted_mass: number | null;
  } | null;
}
export type ObservePrompt = (pair: MicroscopeSelectionPair, body: PromptRequest, signal: AbortSignal) => Promise<PromptObservation>;

const staleSourceCodes = new Set([
  "checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "checkpoint_read_failed", "checkpoint_unreadable",
  "prompt_identity_mismatch", "prompt_source_incomplete", "run_not_found", "run_unreadable", "run_metadata_too_large",
  "archive_files", "location_offline", "location_record_damaged", "location_write_failed", "input_evidence_mismatch",
]);

export function isStalePromptSource(error: unknown): boolean {
  return error instanceof ApiError && staleSourceCodes.has(error.code);
}

function exact(source: MicroscopeSelection) {
  return { run_id: source.runId, step: source.step, expected_revision: source.revision, confirm_private: source.confirmPrivate };
}

function same(source: PromptSource | undefined, expected: MicroscopeSelection) {
  return source?.run_id === expected.runId && source.step === expected.step && source.revision === expected.revision;
}

function parseResponse<T>(raw: string): T | null {
  try {
    return JSON.parse(raw) as T | null;
  } catch {
    return null;
  }
}

function identityMismatch(message: string) {
  return new ApiError({ status: 409, code: "prompt_identity_mismatch", message,
    hint: "Reopen the selected saved steps and calculate again." });
}

export const observePrompt: ObservePrompt = async (pair, body, signal) => {
  const raw = await api.postJsonText("/api/model-prompt/observe", {
    ...body,
    primary: exact(pair.primary),
    ...(pair.comparison && { comparison: exact(pair.comparison) }),
  }, { signal: AbortSignal.any([signal, AbortSignal.timeout(18000)]), cache: "no-store" });
  signal.throwIfAborted();
  const result = parseResponse<PromptObservation>(raw);
  const comparison = pair.comparison ? same(result?.comparison?.source, pair.comparison) : result?.comparison === null;
  if (result?.version !== 1 || result.mode !== "cpu_eval_uncached" || result.primary?.evidence?.kind !== body.view.kind ||
      !same(result.primary?.source, pair.primary) || !comparison ||
      (result.comparison && result.comparison.evidence?.kind !== body.view.kind)) {
    throw identityMismatch("The readout could not be verified against the saved selection.");
  }
  return result;
};

export type GenerationSettings = { mode: "greedy"; steps: number } | {
  mode: "sample"; steps: number; seed: string; temperature: number; top_k: number | null;
};
export interface GenerationRequest {
  input: PromptInput;
  settings: GenerationSettings;
  window_policy: "require_fit";
}
export interface Decision {
  index: number;
  ids: number[];
  first: number;
  total: number;
  token: Piece;
  logits: number[];
  probabilities: number[];
  adjusted: number[];
  selected_probability: number;
  selected_base_probability: number;
  draw: { point: number; lower: number; upper: number; sampled_id: number } | null;
  candidates: Piece[];
}
export interface PromptGeneration {
  version: 1;
  mode: "cpu_eval_uncached";
  dtype: "float32";
  source: PromptSource;
  input: RetainedInput;
  settings: GenerationSettings;
  steps: Decision[];
  accumulated_ids: number[];
}
export type GeneratePrompt = (source: MicroscopeSelection, request: GenerationRequest, signal: AbortSignal) => Promise<PromptGeneration>;

function sameSettings(result: GenerationSettings | undefined, request: GenerationSettings) {
  if (result?.steps !== request.steps || result.mode !== request.mode) return false;
  return result.mode === "greedy" || (request.mode === "sample" && result.seed === request.seed &&
    result.temperature === request.temperature && result.top_k === request.top_k);
}

export const generatePrompt: GeneratePrompt = async (source, body, signal) => {
  const raw = await api.postJsonText("/api/model-prompt/generate", { ...body, primary: exact(source) },
    { signal: AbortSignal.any([signal, AbortSignal.timeout(18000)]), cache: "no-store" });
  signal.throwIfAborted();
  const result = parseResponse<PromptGeneration>(raw);
  if (result?.version !== 1 || result.mode !== "cpu_eval_uncached" || !same(result.source, source) ||
      !Array.isArray(result.steps) || result.steps.length !== body.settings.steps || !sameSettings(result.settings, body.settings) ||
      (body.input.kind === "ids" && (result.source.tokeniser?.sha256 !== body.input.tokeniser_sha256 ||
        !Array.isArray(result.input?.ids) || result.input.ids.length !== body.input.ids.length ||
        (body.input.supplied_window &&
          (result.input.first !== body.input.supplied_window.first || result.input.total !== body.input.supplied_window.total)) ||
        !result.input.ids.every((id, index) => body.input.kind === "ids" && body.input.ids[index] === id)))) {
    throw identityMismatch("The generated pieces could not be verified against this saved input.");
  }
  return result;
};
