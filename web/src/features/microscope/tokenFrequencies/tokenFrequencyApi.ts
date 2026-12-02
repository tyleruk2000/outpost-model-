import { api, ApiError } from "../../../api/client";
import type { TokeniserType } from "../../../api/types";
import type { MicroscopeSelection } from "../selection";

const base = "/api/model-token-frequencies";
const boundedBase64 = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;
export type Split = "train" | "val";
export type FrequencyRequest = {
  source: { run_id: string; step: number; expected_revision: string; format?: MicroscopeSelection["format"]; confirm_private: boolean };
  split: Split;
  scope: "exact";
};
export type FrequencyTicket = FrequencyRequest & { token: string };
export type FrequencyStatus = {
  token: string;
  state: "running" | "ready" | "failed" | "cancelled";
  phase?: "verifying" | "counting";
  done?: number;
  total?: number;
  error?: { code: string; message: string; hint?: string | null };
};
export type FrequencyResult = {
  source: { run_id: string; step: number; revision: string; format: "checkpoint" | "snapshot" };
  split: Split;
  scope: "exact";
  observed_ids: number;
  input: { dataset_id: string; dataset_fingerprint: string; text_sha256: string; ids_sha256: string };
  vocabulary: { id: string; type: TokeniserType; sha256: string; unknown_id: number | null; pieces: string[] };
  counts: number[];
};

function mismatch() {
  return new ApiError({ status: 409, code: "token_frequency_identity_mismatch",
    message: "The result did not match the selected saved model and split.", hint: "Reopen the saved step and count again." });
}

export function frequencyRequest(selection: MicroscopeSelection, split: Split): FrequencyRequest {
  return { source: { run_id: selection.runId, step: selection.step, expected_revision: selection.revision,
    format: selection.format, confirm_private: selection.confirmPrivate }, split, scope: "exact" };
}

export async function startCount(request: FrequencyRequest) {
  // Keep startup alive long enough to cancel a capability that arrives after a view is left.
  const status = await api.post<FrequencyStatus>(`${base}/start`, request);
  if (!/^[A-Za-z0-9_-]{32}$/.test(status.token)) throw mismatch();
  return { status, ticket: { ...request, token: status.token } };
}

export async function readCountStatus(ticket: FrequencyTicket, signal: AbortSignal) {
  const status = await api.post<FrequencyStatus>(`${base}/status`, ticket, { signal });
  signal.throwIfAborted();
  if (status.token !== ticket.token) throw mismatch();
  return status;
}

export async function claimCount(ticket: FrequencyTicket, signal: AbortSignal) {
  const result = await api.post<FrequencyResult>(`${base}/result`, ticket, { signal });
  signal.throwIfAborted();
  const { source, observed_ids: observed, counts, vocabulary } = result;
  if (source?.run_id !== ticket.source.run_id || source.step !== ticket.source.step ||
    source.revision !== ticket.source.expected_revision || result.split !== ticket.split || result.scope !== "exact" ||
    !Number.isSafeInteger(observed) || observed < 0 || observed > 8 * 1024 ** 2 ||
    !Array.isArray(counts) || counts.length === 0 || counts.length > 8192 ||
    !Array.isArray(vocabulary?.pieces) || vocabulary.pieces.length !== counts.length ||
    (vocabulary.type !== "char" && vocabulary.type !== "word" && vocabulary.type !== "bpe") ||
    vocabulary.pieces.some(piece => typeof piece !== "string" ||
      (vocabulary.type === "bpe" && (piece.length === 0 || piece.length > 344 || !boundedBase64.test(piece)))) ||
    counts.some(value => !Number.isSafeInteger(value) || value < 0 || value > observed) ||
    counts.reduce((total, value) => total + value, 0) !== observed) throw mismatch();
  return result;
}

export async function cancelCount(ticket: FrequencyTicket) {
  await api.post(`${base}/cancel`, ticket);
}
