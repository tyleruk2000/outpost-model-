import { api, ApiError } from "../../../api/client";
import type { TokeniserType } from "../../../api/types";

export const MAX_CODE_POINTS = 120;
export const MAX_UTF8_BYTES = 480;
const fingerprint = /^[a-f0-9]{64}$/;

type Source = { id: string; expected_revision?: string };
export type CompareInput = { text: string; a: Source; b: Source };
export type ComparedPiece = {
  id: number;
  text: string;
  byte_start: number;
  byte_end: number;
  kind: "piece" | "unknown" | "partial_utf8";
  bytes_hex?: string;
};
export type ComparedArm = {
  id: string;
  type: TokeniserType;
  revision: string;
  vocab_size: number;
  unknown_id: number | null;
  unknown_positions: number[];
  decoded: string;
  pieces: ComparedPiece[];
};
export type InputEvidence = { code_points: number; utf8_bytes: number; sha256: string };
export type Comparison = { input: InputEvidence; a: ComparedArm; b: ComparedArm };

function matches(source: Source, arm: ComparedArm | undefined): boolean {
  return Boolean(arm && arm.id === source.id && fingerprint.test(arm.revision) &&
    (!source.expected_revision || arm.revision === source.expected_revision));
}

export async function compareTokenisers(
  query: CompareInput, codePoints: number, bytes: number, signal: AbortSignal,
): Promise<Comparison> {
  const raw = await api.postJsonText("/api/tokenisers/compare", query, { signal, cache: "no-store" });
  signal.throwIfAborted();
  const result = JSON.parse(raw) as Comparison;
  if (!matches(query.a, result?.a) || !matches(query.b, result?.b) ||
    result?.input?.code_points !== codePoints || result?.input?.utf8_bytes !== bytes ||
    !fingerprint.test(result?.input?.sha256)) {
    throw new ApiError({ status: 409, code: "tokeniser_compare_identity_mismatch",
      message: "The response does not match both selected tokenisers and the submitted text.",
      hint: "Compare again to check the pair." });
  }
  return result;
}
