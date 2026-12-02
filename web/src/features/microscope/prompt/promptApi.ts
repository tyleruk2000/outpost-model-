import { api, ApiError } from "../../../api/client";
import type { TokeniserType } from "../../../api/types";
import type { MicroscopeSelection, MicroscopeSelectionPair } from "../selection";

export type PromptInput = { kind: "text"; text: string } | {
  kind: "ids"; ids: readonly number[]; tokeniser_sha256: string; supplied_window?: { first: number; total: number };
};
export type Operation =
  | "token_lookup" | "position_lookup" | "embedding_sum" | "attention_norm" | "qkv_projection"
  | "attention_score" | "attention_mask" | "attention_softmax" | "attention_mix" | "attention_projection"
  | "attention_residual" | "mlp_norm" | "mlp_expand" | "gelu" | "mlp_project" | "mlp_residual"
  | "final_norm" | "vocabulary_logit";

export interface OperationView {
  kind: "operation";
  operation: Operation;
  layer?: number;
  head?: number;
  key?: number;
  coordinate?: number;
  part?: "query" | "key" | "value";
  start?: number;
}
export interface SavedWeightCell {
  name: string;
  row: number;
  column: number;
}
export interface OperationTerm {
  index: number;
  left: number | null;
  right: number | null;
  contribution: number | null;
}
export interface OperationEvidence {
  kind: "operation";
  view: OperationView;
  state: "active" | "pass-through" | "disabled" | "replace" | "masked";
  observed: number | null;
  reconstructed: number | null;
  facts: Record<string, number>;
  terms: OperationTerm[];
  omitted_count: number;
  omitted_contribution: number | null;
  weight: SavedWeightCell | null;
  bias: SavedWeightCell | null;
  attention_weights: number[] | null;
}

export type PromptView = { kind: "prediction" } | { kind: "attention"; layer: number; head: number } | {
  kind: "activations"; layer: number; feature_start?: number; feature_count?: number;
} | OperationView;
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
  evidence: PredictionEvidence | AttentionEvidence | ActivationEvidence | OperationEvidence;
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
  return { run_id: source.runId, step: source.step, expected_revision: source.revision, format: source.format, confirm_private: source.confirmPrivate };
}

function same(source: PromptSource | undefined, expected: MicroscopeSelection) {
  return source?.run_id === expected.runId && source.step === expected.step && source.revision === expected.revision &&
    (expected.format === undefined || source.format === expected.format);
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

function exactOperation(arm: EvidenceArm, wanted: OperationView, length: number): boolean {
  const row = arm.evidence;
  if (row.kind !== "operation" || !row.view || Object.keys(row.view).length !== Object.keys(wanted).length ||
      Object.entries(wanted).some(([key, value]) => row.view[key as keyof OperationView] !== value)) return false;
  const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value);
  const optional = (value: unknown) => value === null || finite(value);
  const coordinate = (value: unknown) => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
  const cell = (value: SavedWeightCell | null) => value === null ||
    (value && typeof value.name === "string" && coordinate(value.row) && coordinate(value.column));
  const includesAttention = ["attention_mask", "attention_softmax", "attention_mix"].includes(wanted.operation);
  const actualAttention = includesAttention
    ? Array.isArray(row.attention_weights) && row.attention_weights.length === length && row.attention_weights.every(finite)
    : row.attention_weights === null;
  return actualAttention && (wanted.key === undefined || wanted.key < length) &&
    ["active", "pass-through", "disabled", "replace", "masked"].includes(row.state) &&
    optional(row.observed) && optional(row.reconstructed) && optional(row.omitted_contribution) &&
    coordinate(row.omitted_count) && row.facts !== null && typeof row.facts === "object" && !Array.isArray(row.facts) &&
    Object.values(row.facts).every(finite) && Array.isArray(row.terms) && row.terms.length <= 32 &&
    row.terms.every((term, i) => term?.index === (wanted.start ?? 0) + i &&
      optional(term.left) && optional(term.right) && optional(term.contribution)) && cell(row.weight) && cell(row.bias);
}

function exactOperationInput(result: PromptObservation, body: PromptRequest) {
  const returned = result.input;
  const vocabulary = result.primary.source.architecture?.vocab_size;
  if (!Number.isSafeInteger(vocabulary) || !returned || returned.kind !== body.input.kind || !Array.isArray(returned.ids) ||
      returned.ids.length < 1 || returned.ids.length > 128 || !Array.isArray(returned.pieces) ||
      returned.pieces.length !== returned.ids.length ||
      !returned.ids.every((id, index) => Number.isSafeInteger(id) && id >= 0 &&
        id < vocabulary && returned.pieces[index]?.id === id && typeof returned.pieces[index]?.text === "string") ||
      !Number.isSafeInteger(returned.first) || returned.first < 0 || !Number.isSafeInteger(returned.total) ||
      !Number.isSafeInteger(returned.inspector_crop) || returned.inspector_crop < 0 ||
      returned.total !== returned.first + returned.ids.length ||
      returned.position !== (body.position ?? returned.ids.length - 1) || returned.position >= returned.ids.length ||
      returned.absolute_position !== returned.first + returned.position ||
      (body.window_policy === "require_fit" && returned.inspector_crop !== 0)) return false;
  if (body.input.kind === "text") return returned.first === returned.inspector_crop;
  const known = body.input;
  const window = known.supplied_window ?? { first: 0, total: known.ids.length };
  return returned.first === window.first + returned.inspector_crop && returned.total === window.total &&
    returned.ids.length + returned.inspector_crop === known.ids.length &&
    returned.ids.every((id, i) => id === known.ids[i + returned.inspector_crop]) &&
    result.primary.source.tokeniser?.sha256 === known.tokeniser_sha256 &&
    (!result.comparison || result.comparison.source.tokeniser?.sha256 === known.tokeniser_sha256);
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
  if (body.view.kind === "operation" && (result.dtype !== "float32" ||
      !exactOperationInput(result, body) || !exactOperation(result.primary, body.view, result.input.ids.length) ||
      (result.comparison && !exactOperation(result.comparison, body.view, result.input.ids.length)))) {
    throw identityMismatch("The operation receipt does not match the requested cell and input.");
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


export interface MatchedScore {
  version: 1;
  mode: "cpu_eval_uncached";
  dtype: "float32";
  metric: "nats_per_target";
  population: {
    split: "validation"; text_sha256: string; ids_sha256: string; tokeniser_sha256: string;
    target_ids_sha256: string; first_index: number; targets: number; max_history: number;
  };
  primary: ScoredSave;
  comparison: ScoredSave;
  prefix: Piece[];
  examples: { index: number; target: Piece; history: number; primary_loss: number; comparison_loss: number }[];
}

type ScoredSave = { source: Pick<PromptSource, "run_id" | "step" | "format" | "revision">;
  dataset_id: string; dataset_fingerprint: string; mean_nats_per_target: number };

export async function scoreMatched(primary: MicroscopeSelection, comparison: MicroscopeSelection,
  settings: { history: number; targets: number }, vocabulary: string, signal: AbortSignal): Promise<MatchedScore> {
  const raw = await api.postJsonText("/api/model-prompt/score-matched", {
    primary: exact(primary), comparison: exact(comparison), ...settings,
  }, { signal: AbortSignal.any([signal, AbortSignal.timeout(18000)]), cache: "no-store" });
  signal.throwIfAborted();
  const result = parseResponse<MatchedScore>(raw);
  const population = result?.population;
  const validDigest = (value: unknown) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
  const score = (value: unknown) => typeof value === "number" && Number.isFinite(value) && value >= 0;
  function source(arm: ScoredSave | undefined, expected: MicroscopeSelection) {
    return arm?.source?.run_id === expected.runId && arm.source.step === expected.step &&
      arm.source.revision === expected.revision && arm.source.format === expected.format &&
      validDigest(arm.dataset_fingerprint) && score(arm.mean_nats_per_target);
  }
  if (result?.version !== 1 || result.mode !== "cpu_eval_uncached" || result.dtype !== "float32" || result.metric !== "nats_per_target" ||
      !population || population.split !== "validation" || population.max_history !== settings.history || population.first_index !== 1 ||
      population.tokeniser_sha256 !== vocabulary ||
      !Number.isSafeInteger(population.targets) || population.targets < 1 || population.targets > settings.targets ||
      ![population.text_sha256, population.ids_sha256, population.tokeniser_sha256, population.target_ids_sha256].every(validDigest) ||
      !source(result.primary, primary) || !source(result.comparison, comparison) ||
      !Array.isArray(result.prefix) || result.prefix.length !== population.targets + 1 ||
      !result.prefix.every(piece => Number.isSafeInteger(piece?.id) && piece.id >= 0 && typeof piece.text === "string") ||
      !Array.isArray(result.examples) || result.examples.length !== population.targets ||
      !result.examples.every((row, i) => row?.index === i + 1 && row.history === Math.min(row.index, settings.history) &&
        row.target?.id === result.prefix[row.index]?.id && row.target.text === result.prefix[row.index]?.text &&
        score(row.primary_loss) && score(row.comparison_loss))) {
    throw identityMismatch("The matched score could not be verified against both saved selections.");
  }
  return result;
}
