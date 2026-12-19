import { useQuery } from "@tanstack/react-query";
import { api, ApiError } from "../../api/client";
import type { Token, TokeniserType } from "../../api/types";
import { visibleText } from "../../components/TokenStrip";
import { BUSY_RETRY_DELAYS_MS } from "../microscope/useSavedObservations";
import type { Piece } from "../microscope/prompt/promptApi";

/** A candidate's name: words for a piece that has no visible text, the piece itself otherwise. */
export type CandidateName = { text: string; literal: boolean };

/** The words for a space, a line break, a tab and the unknown token, as the Tiny update story says them. */
export function candidateName(text: string, type: TokeniserType): CandidateName {
  if (text === " ") return { text: "space", literal: false };
  if (text === "\n") return { text: "line break", literal: false };
  if (text === "\t") return { text: "tab", literal: false };
  // A byte-pair token holding part of a character decodes as the replacement character;
  // in a character or whole-word vocabulary that character is the unknown token.
  if (text === "�") return { text: type === "bpe" ? "part of a character" : "unknown token", literal: false };
  return { text: visibleText(text) || "∅", literal: true };
}

/** A window piece carries its kind, which settles unknown and part-character pieces exactly. */
export function windowPieceName(piece: Piece, type: TokeniserType): CandidateName {
  if (piece.kind === "unknown") return { text: "unknown token", literal: false };
  if (piece.kind === "partial_utf8") return { text: "part of a character", literal: false };
  return candidateName(piece.text, type);
}

export type LessonVocabulary =
  | { status: "named"; text: readonly string[] }
  | { status: "reading" }
  | { status: "changed" }
  | { status: "unavailable" };

const isBusy = (error: unknown) => error instanceof ApiError && error.status === 409 && /busy/.test(error.code);

/**
 * The whole vocabulary of the lesson's tokeniser (`GET /api/tokenisers/{id}/vocab?with_revision=true`),
 * to name candidates outside the selected window, whose pieces the window's own rows do not carry.
 * The read is used only when its revision equals the tokeniser identity the lesson verified; a
 * tokeniser changed since then could name an ID wrongly, so its names are not shown. A read refused
 * as busy waits and tries again with the saved-model reads' bounded back-off.
 */
export function useLessonVocabulary(tokeniser: { id: string; sha256: string }, enabled = true): LessonVocabulary {
  const read = useQuery({
    queryKey: ["tokeniser-vocabulary-with-revision", tokeniser.id],
    queryFn: ({ signal }) => api.get<{ revision: string; tokens: Token[] }>(
      `/api/tokenisers/${encodeURIComponent(tokeniser.id)}/vocab?with_revision=true`, { signal }),
    enabled,
    staleTime: Infinity,
    retry: (failures, error) => isBusy(error) && failures < BUSY_RETRY_DELAYS_MS.length,
    retryDelay: failures => BUSY_RETRY_DELAYS_MS[Math.min(failures, BUSY_RETRY_DELAYS_MS.length - 1)]!,
  });
  if (read.isPending) return { status: "reading" };
  if (read.isError) return { status: "unavailable" };
  const { revision, tokens } = read.data;
  if (revision !== tokeniser.sha256) return { status: "changed" };
  if (!Array.isArray(tokens) || !tokens.every((token, id) => token.id === id && typeof token.text === "string")) return { status: "unavailable" };
  return { status: "named", text: tokens.map(token => token.text) };
}

/** Why some candidates show an ID alone, or nothing when every one is named. */
export function unnamedReason(vocabulary: LessonVocabulary): string | null {
  if (vocabulary.status === "changed") return "The saved tokeniser has changed since this model was trained, so a candidate outside this window is shown by its ID alone: naming it from the changed vocabulary could be wrong.";
  if (vocabulary.status === "unavailable") return "The tokeniser’s vocabulary could not be read, so a candidate outside this window is shown by its ID alone. Open this stage again to retry.";
  if (vocabulary.status === "reading") return "Reading the tokeniser’s vocabulary to name candidates outside this window.";
  return null;
}

/** Names every ID it can: from the window's own pieces first, then from the verified vocabulary. */
export function candidateNamer(pieces: readonly Piece[], vocabulary: LessonVocabulary, type: TokeniserType) {
  const known = new Map(pieces.map(piece => [piece.id, piece]));
  return (id: number): CandidateName | undefined => {
    const piece = known.get(id);
    if (piece) return windowPieceName(piece, type);
    const text = vocabulary.status === "named" ? vocabulary.text[id] : undefined;
    return text === undefined ? undefined : candidateName(text, type);
  };
}
