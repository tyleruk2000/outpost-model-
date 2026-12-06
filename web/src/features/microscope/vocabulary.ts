import { api } from "../../api/client";
import { visibleText } from "../../components/TokenStrip";
import type { Piece } from "./prompt/promptApi";
import type { MicroscopeSelection } from "./selection";

type Source = { run_id: string; step: number; revision: string; format: "checkpoint" | "snapshot" };

/**
 * The piece for every token ID of one verified save, in ID order
 * (`POST /api/model-tensors/vocabulary`, server/modellab/inspect/model_tensor_routes.py). The read is
 * pinned to the save's revision and asks the same private-data consent as every other microscope read.
 * Pieces only label numbers already shown, so a failed or mismatched read gives `undefined`, never an error.
 */
export async function readVocabulary(selection: MicroscopeSelection, signal: AbortSignal): Promise<Piece[] | undefined> {
  const { runId, step, revision, format, confirmPrivate } = selection;
  try {
    const result = await api.post<{ source: Source; pieces: Piece[] }>("/api/model-tensors/vocabulary", {
      primary: { run_id: runId, step, expected_revision: revision, format, confirm_private: confirmPrivate },
    }, { signal });
    const { source, pieces } = result;
    const pinned = source.run_id === runId && source.step === step && source.revision === revision &&
      (format === undefined || source.format === format);
    return pinned && Array.isArray(pieces) && pieces.every((piece, id) => piece.id === id && typeof piece.text === "string")
      ? pieces : undefined;
  } catch {
    return undefined;
  }
}

/** A piece as a short visible label: whitespace drawn as ␣, ↵ and ⇥, cut to `limit` characters. */
export function shortPiece(piece: Piece, limit = 8): string {
  if (piece.kind === "unknown") return "unknown";
  const characters = Array.from(visibleText(piece.text));
  return characters.length <= limit ? characters.join("") : `${characters.slice(0, limit - 1).join("")}…`;
}
