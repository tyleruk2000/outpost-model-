import { api, ApiError } from "../../../api/client";
import type { TokeniserType } from "../../../api/types";
import type { MicroscopeSelection } from "../selection";

type Split = "train" | "val";
type Shape = [number, number];

export type TargetSelection =
  | { mode: "excerpt"; split: Split; start: number; count: number; width: number }
  | { mode: "stream_window"; split: Split; start: number; width: number }
  | { mode: "next_batch"; split: "train"; row: number; column: number };

export type TargetPiece = {
  id: number;
  text: string;
  kind: "piece" | "unknown" | "partial_utf8";
  bytes_hex: string | null;
};

export type TargetRow = {
  batch_row: number | null;
  stream_start: number | null;
  column: number;
  ids: number[];
  inputs: number[];
  targets: number[];
  pieces: TargetPiece[];
  decoded_text: string;
};

export type TargetData = {
  source: { run_id: string; step: number; revision: string; format: "checkpoint" | "snapshot" };
  mode: TargetSelection["mode"];
  split: Split;
  tokeniser: { id: string; type: TokeniserType; sha256: string };
  dataset: {
    id: string;
    current_fingerprint: string | null;
    recorded_fingerprint: string;
    current_text_sha256: string;
    recorded_text_sha256: string;
    split_text_match: boolean;
    stream_ids_sha256: string | null;
  } | null;
  saved_shape: Shape;
  shown_shape: Shape;
  stream_tokens: number | null;
  rows: TargetRow[];
  mask: { enabled: boolean; input_positions: number; positions: number[]; visible_counts: number[]; cells: boolean[][] };
  excerpt: {
    kind: "prepared";
    start: number;
    end: number;
    split_chars: number;
    text: string;
    origins: { kind: "document" | "separator"; start: number; end: number; source_index: number | null;
      document_index: number | null; document_start: number | null }[];
    original: { text: string; document_start: number } | null;
    encoded_tokens: number;
  } | null;
  next_batch: {
    status: "not_requested" | "unavailable" | "reproduced";
    update: number | null;
    sampling: "random" | "epochs" | null;
    epoch: number | null;
    reason: "weights_only" | "no_scheduled_update" | "invalid_batch_state" | "invalid_sampling" | null;
  };
};

export async function readTargets(source: MicroscopeSelection, selection: TargetSelection, signal: AbortSignal,
                                  confirmCurrentPrivate = false): Promise<TargetData> {
  const result = await api.post<TargetData>("/api/model-targets/read", {
    source: { run_id: source.runId, step: source.step, expected_revision: source.revision,
      format: source.format, confirm_private: source.confirmPrivate },
    selection,
    ...(confirmCurrentPrivate ? { confirm_current_private: true } : {}),
  }, { signal });
  if (result.source.run_id !== source.runId || result.source.step !== source.step || result.source.revision !== source.revision ||
      result.mode !== selection.mode || result.split !== selection.split) {
    throw new ApiError({ status: 409, code: "target_identity_mismatch", message: "The reply does not match this selection.",
      hint: "Reopen the saved step and try the read again." });
  }
  return result;
}
