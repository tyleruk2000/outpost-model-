import type { Merge } from "../../api/types";
import { BYTE_COUNT } from "../tokenisers/index.bpe";
import type { PairCount, SourceOccurrence, TokeniserLessonResult, TrainingRound } from "./tokeniserLessonApi";

export interface ByteSpan { start: number; end: number }
export interface PositionedId extends ByteSpan { id: number }
export interface SourceCharacter extends ByteSpan { text: string; index: number; bytes: Uint8Array }
export interface AncestryNode extends PositionedId {
  join?: { rule: Merge; left: AncestryNode; right: AncestryNode };
}

const utf8 = new TextEncoder();
const strictUtf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

export function byteSpan({ byte_start, byte_end }: SourceOccurrence): ByteSpan {
  return { start: byte_start, end: byte_end };
}

export function interval({ start, end }: ByteSpan): string {
  return `[${start}, ${end})`;
}

export function intersects(a: ByteSpan, b: ByteSpan): boolean {
  return a.start < b.end && b.start < a.end;
}

/** Read complete UTF-8, preserving a literal BOM or replacement character. */
export function decodeCompleteUtf8(bytes: Uint8Array): string | null {
  try {
    return strictUtf8.decode(bytes);
  } catch {
    return null;
  }
}

export function completeUtf8(bytes: Uint8Array): boolean {
  return decodeCompleteUtf8(bytes) !== null;
}

export function sourceCharacters(text: string, start = 0): SourceCharacter[] {
  return Array.from(text, (text, index) => {
    const bytes = utf8.encode(text);
    const end = start + bytes.length;
    const character = { text, index, bytes, start, end };
    start = end;
    return character;
  });
}

export function placeIds(ids: number[], bytes: Uint8Array[], start = 0): PositionedId[] {
  return ids.map(id => {
    const end = start + bytes[id]!.length;
    const piece = { id, start, end };
    start = end;
    return piece;
  });
}

export function pairPlaces(pieces: PositionedId[], pair: PairCount): ByteSpan[] {
  const matches: ByteSpan[] = [];
  for (let i = 1; i < pieces.length; i++) {
    const left = pieces[i - 1]!;
    const right = pieces[i]!;
    if (left.id === pair.left && right.id === pair.right) matches.push({ start: left.start, end: right.end });
  }
  return matches;
}

export function fittingFrames(result: TokeniserLessonResult): TrainingRound[] {
  // A natural stop already records its terminal frame, while the cap follows a join.
  return result.outcome === "merge_limit"
    ? [...result.rounds, { chunks: result.final_chunks, pairs: [], replacements: 0 }]
    : result.rounds;
}

export function pieceAncestry(piece: PositionedId, rules: Merge[], bytes: Uint8Array[]): AncestryNode {
  const rule = rules[piece.id - BYTE_COUNT];
  if (!rule) return piece;
  const middle = piece.start + bytes[rule.left.id]!.length;
  return { ...piece, join: {
    rule,
    left: pieceAncestry({ start: piece.start, end: middle, id: rule.left.id }, rules, bytes),
    right: pieceAncestry({ start: middle, end: piece.end, id: rule.right.id }, rules, bytes),
  } };
}

/** Undo only the later joins in a recorded final piece to see its earlier IDs. */
export function beforeRule(node: AncestryNode, index: number): AncestryNode[] {
  if (!node.join || node.join.rule.index < index) return [node];
  return [...beforeRule(node.join.left, index), ...beforeRule(node.join.right, index)];
}
