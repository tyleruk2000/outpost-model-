import { api, ApiError } from "../../api/client";
import { visibleText } from "../../components/TokenStrip";
import type { Piece } from "./prompt/promptApi";
import type { MicroscopeSelection } from "./selection";
import { BUSY_RETRY_DELAYS_MS } from "./useSavedObservations";

type Source = { run_id: string; step: number; revision: string; format: "checkpoint" | "snapshot" };

/**
 * The piece for every token ID of one verified save, in ID order
 * (`POST /api/model-tensors/vocabulary`, server/modellab/inspect/model_tensor_routes.py). The read is
 * pinned to the save's revision and asks the same private-data consent as every other microscope read.
 * Pieces only label numbers already shown, so a failed or mismatched read gives `undefined`, never an error.
 * The server reads one saved model at a time: a read refused as busy (`model_state_busy`, for instance just
 * after a capture or while another panel reads) waits and tries again with the same bounded back-off as the
 * other saved model reads, `BUSY_RETRY_DELAYS_MS`, before giving up.
 */
export async function readVocabulary(selection: MicroscopeSelection, signal: AbortSignal): Promise<Piece[] | undefined> {
  for (const delay of [...BUSY_RETRY_DELAYS_MS, null]) {
    const answer = await readOnce(selection, signal);
    if (answer !== "busy") return answer;
    if (delay === null || signal.aborted) return undefined;
    await new Promise<void>(resolve => {
      const timer = window.setTimeout(done, delay);
      signal.addEventListener("abort", done, { once: true });
      function done() { window.clearTimeout(timer); signal.removeEventListener("abort", done); resolve(); }
    });
  }
  return undefined;
}

async function readOnce(selection: MicroscopeSelection, signal: AbortSignal): Promise<Piece[] | undefined | "busy"> {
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
  } catch (error) {
    return error instanceof ApiError && error.code === "model_state_busy" ? "busy" : undefined;
  }
}

/** A piece as a short visible label: whitespace drawn as ␣, ↵ and ⇥, cut to `limit` characters. */
export function shortPiece(piece: Piece, limit = 8): string {
  if (piece.kind === "unknown") return "unknown";
  const characters = Array.from(visibleText(piece.text));
  return characters.length <= limit ? characters.join("") : `${characters.slice(0, limit - 1).join("")}…`;
}
