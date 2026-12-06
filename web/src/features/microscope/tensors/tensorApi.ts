import { api, ApiError } from "../../../api/client";
import type { ModelManifest } from "../modelState";
import type { Piece } from "../prompt/promptApi";
import { canReadSavedEvidence, type MicroscopeSelection, type MicroscopeSelectionPair } from "../selection";

export type TensorInfo = {
  name: string; shape: number[]; dtype: "float32"; elements: number; payload_bytes: number;
  aliases: string[]; role: string;
};
export type TensorArray = "weight" | "first_moment" | "second_moment";
export type ExportFormat = "json" | "csv" | "npz";
export type CellValue = number | "nan" | "+inf" | "-inf" | null;
export type TensorCatalogue = {
  manifest: ModelManifest;
  tensors: TensorInfo[];
  optimiser: {
    status: "verified" | "empty" | "unavailable";
    algorithm: "AdamW" | null;
    reason: string | null;
    states: { name: string; step: number; group: number }[];
    group_learning_rates: number[];
  };
};
export type Statistics = {
  scope: "full_tensor"; finite: number; nonfinite: number;
  minimum: number | null; maximum: number | null; mean: number | null; population_stddev: number | null;
  histogram: { edges: number[]; counts: number[] };
};
export type TensorCoordinates = { row: number; column: number; rows: number; columns: number };
type WindowSource = { run_id: string; step: number; revision: string; format: "checkpoint" | "snapshot" };
export type WindowArm = { source: WindowSource; values: CellValue[]; statistics: Statistics; optimiser_step: number | null };
export type TensorWindow = {
  name: string;
  tensor: TensorInfo;
  axes: ("row" | "column" | "index")[];
  scope: "parameter_window" | "optimiser_moment_window";
  order: "row-major";
  array: TensorArray;
  window: TensorCoordinates;
  primary: WindowArm;
  comparison: WindowArm | null;
  difference: { operation: "B-A"; values: CellValue[] } | null;
  /** The piece for each shown row when the rows are token IDs (tok_emb.weight, head.weight). */
  row_pieces?: Piece[] | null;
};
export type TensorQuery = TensorCoordinates & { name: string; array: TensorArray };

const base = "/api/model-tensors";

function source({ runId, step, revision, format, confirmPrivate }: MicroscopeSelection) {
  return { run_id: runId, step, expected_revision: revision, format, confirm_private: confirmPrivate };
}

function assertIdentity(actual: WindowSource, pinned: MicroscopeSelection) {
  if (actual.run_id !== pinned.runId || actual.step !== pinned.step || actual.revision !== pinned.revision ||
      (pinned.format !== undefined && actual.format !== pinned.format)) {
    throw new ApiError({ status: 409, code: "tensor_identity_mismatch",
      message: "The response does not match the selected saved model.", hint: "Reopen the saved step and try again." });
  }
}

function body({ primary, comparison }: MicroscopeSelectionPair, query: TensorQuery) {
  return { primary: source(primary), comparison: query.array === "weight" && comparison ? source(comparison) : undefined, ...query };
}

export type CatalogueRead = { catalogue: TensorCatalogue; raw: string };

export async function readCatalogue(primary: MicroscopeSelection, signal: AbortSignal): Promise<CatalogueRead> {
  const raw = await api.postJsonText(`${base}/catalogue`, { primary: source(primary) }, { signal, cache: "no-store" });
  signal.throwIfAborted();
  const catalogue = JSON.parse(raw) as TensorCatalogue;
  assertIdentity(catalogue.manifest, primary);
  return { catalogue, raw };
}

export async function readWindow(pair: MicroscopeSelectionPair, query: TensorQuery, signal: AbortSignal) {
  const result = await api.post<TensorWindow>(`${base}/window`, body(pair, query), { signal });
  signal.throwIfAborted();
  assertIdentity(result.primary.source, pair.primary);
  const expectPair = query.array === "weight" && pair.comparison;
  if (expectPair && result.comparison) assertIdentity(result.comparison.source, expectPair);
  const { window: actual } = result;
  if (result.name !== query.name || result.array !== query.array || actual.row !== query.row ||
      actual.column !== query.column || actual.rows !== query.rows || actual.columns !== query.columns ||
      Boolean(result.comparison) !== Boolean(expectPair) || Boolean(result.difference) !== Boolean(expectPair)) {
    throw new ApiError({ status: 409, code: "tensor_identity_mismatch",
      message: "The response does not match the chosen tensor window.", hint: "Reopen the saved step and try again." });
  }
  return result;
}

export async function downloadWindow(pair: MicroscopeSelectionPair, query: TensorQuery, format: ExportFormat, signal: AbortSignal) {
  if (!canReadSavedEvidence(pair.authorise, signal)) return false;
  const blob = await api.postBlob(`${base}/export`, { ...body(pair, query), format }, { signal });
  if (!canReadSavedEvidence(pair.authorise, signal)) return false;
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `step-${pair.primary.step}-${query.name}-${query.array}.${format}`;
  try {
    if (!canReadSavedEvidence(pair.authorise, signal)) return false;
    link.click();
    return true;
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}
