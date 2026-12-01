import { visibleText, type TokenMark } from "../../../components/TokenStrip";
import type { Piece } from "./promptApi";

export function piecesForStrip(pieces: Piece[], generated = false) {
  const marks: Record<number, TokenMark> = {};
  const partial = new Set<number>();
  pieces.forEach((piece, position) => {
    if (generated) marks[position] = "generated";
    else if (piece.kind === "unknown") marks[position] = "unknown";
    if (piece.kind === "partial_utf8") partial.add(piece.id);
  });
  return { marks, isPartial: (token: { id: number }) => partial.has(token.id) };
}

export function pieceKind(piece: Piece): string {
  if (piece.kind === "unknown") return "Unknown token";
  if (piece.kind === "partial_utf8") return "Partial Unicode piece";
  return "";
}

export function describePiece(piece: Piece): string {
  return [`${visibleText(piece.text)}, ID ${piece.id}`, pieceKind(piece)].filter(Boolean).join(", ");
}
