import { ApiError } from "../../../api/client";
import type { TokeniserType } from "../../../api/types";
import { exactText, visibleText } from "../../../components/TokenStrip";
import { requireAccess, sessionGeneration } from "../../../api/accessSession";
import type { MicroscopeSelection } from "../selection";

export type SavedSource = Readonly<{ run_id: string; step: number; revision: string; format: "checkpoint" | "snapshot" }>;
export type TokenPiece = Readonly<{ id: number; text: string; kind: "piece" | "unknown" | "partial_utf8"; bytes_hex?: string | null }>;
export type Coordinates = readonly [number, number, number];
export type Spread = Readonly<{ total: number; shown: number; fraction: number | null }>;
export type Frame = Readonly<{
  source: SavedSource; coordinates: readonly Coordinates[]; spread_2d: Spread; spread_3d: Spread;
}>;
export type Receipt = Readonly<{
  method: "fixed_reference_pca_v1"; reference: SavedSource; tensor: "tok_emb.weight"; shape: readonly [number, number];
  tokeniser: Readonly<{ id: string; type: TokeniserType; sha256: string }>;
  pieces: readonly TokenPiece[];
  basis: Readonly<{ mean: readonly number[]; axes: readonly (readonly number[])[]; rank: number;
    eigenvalue_threshold: number; tied_blocks: readonly (readonly [number, number])[] }>;
  frames: readonly Frame[]; radius_2d: number; radius_3d: number;
}>;
export type TokenFrame = Readonly<{
  source: SavedSource; row: readonly number[]; norm: number; cosine_defined: boolean;
  vocabulary: number; candidates: number; scored: number; undefined: number; returned: number;
  neighbours: readonly Readonly<{ token_id: number; cosine: number }>[];
}>;
export type TokenEvidence = Readonly<{ token_id: number; tensor: "tok_emb.weight"; frames: readonly TokenFrame[] }>;
export type Progress = Readonly<{ ticket: string; phase: "queued" | "reading" | "calculating" | "cancelling" | "cancelled"; ordinal?: number; total?: number }>;
type Problem = { code: string; message: string; hint?: string | null; step?: number | null };
type Failed = Readonly<{ ticket: string; phase: "failed"; error: Problem }>;
export type Ready = Readonly<{ ticket: string; phase: "ready"; expires_in_ms: number; receipt: Receipt }>;

export const maxFrames = 4;
const base = "/api/model-projections";
const ticketPattern = /^[A-Za-z0-9_-]{32}$/;
const finite = (value: number) => typeof value === "number" && Number.isFinite(value);
const fraction = (value: number | null) => value === null || (finite(value) && value >= 0 && value <= 1);

export class ProjectionError extends ApiError {
  constructor(problem: Problem, status = 409) {
    super({ status, ...problem });
    const step = problem.step;
    this.step = typeof step === "number" && Number.isSafeInteger(step) && step >= 0 ? step : undefined;
  }
  readonly step: number | undefined;
}

function invalidReply(): ApiError {
  return new ApiError({ status: 409, code: "projection_reply_mismatch",
    message: "The embedding evidence did not match the selected saved states.",
    hint: "Check the selected steps and start a new analysis." });
}

function validExpiry(ms: number) {
  return Number.isSafeInteger(ms) && ms > 0 && ms <= 120_000;
}

function sameIdentity(left: SavedSource, right: SavedSource) {
  return left.run_id === right.run_id && left.step === right.step && left.revision === right.revision &&
    left.format === right.format;
}

function matchedSource(source: SavedSource, selections: readonly MicroscopeSelection[]) {
  return (source.format === "checkpoint" || source.format === "snapshot") && selections.some(choice =>
    source.run_id === choice.runId && source.step === choice.step && source.revision === choice.revision);
}

function validReceipt(receipt: Receipt, sources: readonly MicroscopeSelection[], reference: number) {
  const [vocabulary, width] = receipt.shape;
  if (receipt.method !== "fixed_reference_pca_v1" || receipt.tensor !== "tok_emb.weight" ||
      receipt.reference.step !== reference || !matchedSource(receipt.reference, sources) ||
      !Number.isSafeInteger(vocabulary) || vocabulary < 1 || vocabulary > 4096 ||
      !Number.isSafeInteger(width) || width < 1 || width > 384 ||
      typeof receipt.tokeniser.id !== "string" || !/^[a-f0-9]{64}$/.test(receipt.tokeniser.sha256) ||
      !["char", "bpe"].includes(receipt.tokeniser.type) ||
      receipt.pieces.length !== vocabulary || receipt.frames.length !== sources.length ||
      receipt.basis.mean.length !== width || !receipt.basis.mean.every(finite) ||
      !Number.isSafeInteger(receipt.basis.rank) || receipt.basis.rank < 0 || receipt.basis.rank > width ||
      receipt.basis.axes.length !== Math.min(3, receipt.basis.rank) ||
      !receipt.basis.axes.every(axis => axis.length === width && axis.every(finite)) ||
      !finite(receipt.basis.eigenvalue_threshold) || receipt.basis.eigenvalue_threshold < 0 ||
      !receipt.basis.tied_blocks.every(([first, end]) => Number.isSafeInteger(first) && Number.isSafeInteger(end) &&
        first >= 0 && first < Math.min(3, receipt.basis.rank) && end > first + 1 && end <= receipt.basis.rank) ||
      ![receipt.radius_2d, receipt.radius_3d].every(value => finite(value) && value >= 0)) return false;
  return receipt.pieces.every((piece, id) => piece.id === id && typeof piece.text === "string" &&
      ["piece", "unknown", "partial_utf8"].includes(piece.kind)) &&
    new Set(receipt.frames.map(frame => frame.source.step)).size === sources.length &&
    receipt.frames.some(frame => sameIdentity(frame.source, receipt.reference)) &&
    receipt.frames.every(frame => matchedSource(frame.source, sources) && frame.coordinates.length === vocabulary &&
      frame.coordinates.every(row => row.length === 3 && row.every(finite)) &&
      [frame.spread_2d, frame.spread_3d].every(spread => fraction(spread.fraction) &&
        finite(spread.total) && spread.total >= 0 && finite(spread.shown) && spread.shown >= 0));
}

function validResponse(check: () => boolean) {
  try {
    if (check()) return;
  } catch {
    // A malformed shape can fail before all required fields are checked.
  }
  throw invalidReply();
}

async function post(operation: string, body: object, signal: AbortSignal) {
  const generation = sessionGeneration();
  let response: Response;
  try {
    response = await fetch(`${base}/${operation}`, {
      method: "POST", headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify(body), signal, cache: "no-store",
    });
  } catch {
    signal.throwIfAborted();
    throw new ApiError({ status: 0, code: "server_unreachable", message: "The lab's server did not answer." });
  }
  const raw = await response.text();
  signal.throwIfAborted();
  if (!response.ok) {
    let problem: Problem | undefined;
    try {
      problem = (JSON.parse(raw) as { error?: Problem }).error;
    } catch {
      // The response may be from a proxy rather than the lab.
    }
    if (!problem || typeof problem.code !== "string" || typeof problem.message !== "string") {
      throw new ApiError({ status: response.status, code: "server_error",
        message: `The lab answered with an error (status ${response.status}).` });
    }
    if (response.status === 401 && problem.code === "access_required" && generation === sessionGeneration()) {
      requireAccess(true);
    }
    throw new ProjectionError(problem, response.status);
  }
  return raw;
}

async function read<T>(operation: string, body: object, signal: AbortSignal): Promise<T> {
  const raw = await post(operation, body, signal);
  try {
    return JSON.parse(raw) as T;
  } catch {
    throw invalidReply();
  }
}

export async function startProjection(sources: readonly MicroscopeSelection[], referenceStep: number): Promise<string> {
  const status = await read<Progress>("start", { reference_step: referenceStep, sources: sources.map(source => ({
    run_id: source.runId, step: source.step, expected_revision: source.revision, format: source.format, confirm_private: source.confirmPrivate,
  })) }, AbortSignal.timeout(8000));
  validResponse(() => ticketPattern.test(status.ticket) && ["queued", "reading", "calculating"].includes(status.phase));
  return status.ticket;
}

export async function projectionStatus(ticket: string, sources: readonly MicroscopeSelection[], reference: number,
                                       confirm_private: boolean, signal: AbortSignal): Promise<Progress | Ready> {
  const status = await read<Progress | Ready | Failed>("status", { ticket, confirm_private }, signal);
  validResponse(() => status.ticket === ticket);
  if (status.phase === "failed") {
    validResponse(() => typeof status.error.code === "string" && typeof status.error.message === "string");
    throw new ProjectionError(status.error);
  }
  if (status.phase === "ready") {
    validResponse(() => validExpiry(status.expires_in_ms) && validReceipt(status.receipt, sources, reference));
  } else if (!["queued", "reading", "calculating", "cancelling", "cancelled"].includes(status.phase)) {
    throw invalidReply();
  }
  return status;
}

export async function verifyProjection(ticket: string, receipt: Receipt, confirm_private: boolean, signal: AbortSignal) {
  const answer = await read<{ sources: SavedSource[]; expires_in_ms: number }>("verify", { ticket, confirm_private }, signal);
  validResponse(() => validExpiry(answer.expires_in_ms) && answer.sources.length === receipt.frames.length &&
    answer.sources.every((source, index) => sameIdentity(source, receipt.frames[index]!.source)));
  return answer.expires_in_ms;
}

export async function readToken(ticket: string, receipt: Receipt, confirm_private: boolean, token_id: number,
                                sources: readonly SavedSource[], signal: AbortSignal) {
  const evidence = await read<TokenEvidence>("token", { ticket, confirm_private, token_id, steps: sources.map(source => source.step) }, signal);
  validResponse(() => evidence.tensor === receipt.tensor && evidence.token_id === token_id &&
    evidence.frames.length === sources.length && evidence.frames.every((frame, index) => {
      return sameIdentity(frame.source, sources[index]!) && frame.row.length === receipt.shape[1] && frame.row.every(finite) &&
        frame.vocabulary === receipt.shape[0] && frame.neighbours.length === frame.returned && frame.returned <= 12 &&
        finite(frame.norm) && frame.norm >= 0 && frame.cosine_defined === (frame.norm > 0) &&
        frame.neighbours.every(item => item.token_id !== token_id && Number.isSafeInteger(item.token_id) &&
          item.token_id >= 0 && item.token_id < frame.vocabulary && finite(item.cosine) && Math.abs(item.cosine) <= 1);
    }));
  return evidence;
}

export async function exportProjection(ticket: string, receipt: Receipt, confirm_private: boolean, signal: AbortSignal) {
  const raw = await post("export", { ticket, confirm_private }, signal);
  validResponse(() => {
    const copy: Receipt = JSON.parse(raw);
    return Object.keys(copy).length === Object.keys(receipt).length && JSON.stringify(copy) === JSON.stringify(receipt);
  });
  return new Blob([raw], { type: "application/json" });
}

export async function cancelProjection(ticket: string, signal?: AbortSignal) {
  const timeout = AbortSignal.timeout(2500);
  const reply = await read<Progress>("cancel", { ticket }, signal ? AbortSignal.any([signal, timeout]) : timeout);
  validResponse(() => reply.ticket === ticket && (reply.phase === "cancelling" || reply.phase === "cancelled"));
  return reply.phase;
}

export function pieceLabel(piece: TokenPiece) {
  if (piece.kind === "unknown") return "Unknown";
  if (piece.kind === "partial_utf8") return `Bytes ${piece.bytes_hex ?? ""}`;
  return visibleText(piece.text);
}

export function matchesPiece(piece: TokenPiece, query: string) {
  const q = query.trim().toLowerCase();
  const id = /^id\s+([0-9]+)$/i.exec(q);
  if (id) return piece.id === Number(id[1]);
  if (!q) return !query || piece.text.includes(query);
  if (/^[0-9]+$/.test(q) && piece.id === Number(q)) return true;
  return [piece.text, exactText(piece.text), pieceLabel(piece), piece.bytes_hex ?? ""]
    .some(text => text.toLowerCase().includes(q));
}
