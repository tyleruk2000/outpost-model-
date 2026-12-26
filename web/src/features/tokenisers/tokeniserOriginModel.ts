import type { DatasetInfo, Merge, Token } from "../../api/types";
import { decodeCompleteUtf8 } from "../learn/tokeniserLessonOrigin";
import { BYTE_COUNT } from "./bpe";
import type { RevisionEncoded } from "../../api/tokeniserQueries";

export type SourceSplit = "train" | "val";

export type SourceSegment = { start: number; end: number } & (
  | { kind: "document"; source_index: number; doc_index: number; document: string; document_start: number }
  | { kind: "separator" | "legacy" }
);

export interface SourcePage {
  text: string;
  start: number;
  next: string | null;
  segments?: SourceSegment[];
}

export interface SourceExcerpt {
  page: SourcePage;
  split: SourceSplit;
  start: number;
  end: number;
}

interface Pick {
  tokeniserId: string;
  revision: string;
  token: Token;
}

interface EncodedPick extends Pick {
  encoded: RevisionEncoded;
  index: number;
  unknown: boolean;
}

export type OriginPick =
  | (Pick & { kind: "vocabulary" })
  | (EncodedPick & { kind: "newText" })
  | (EncodedPick & { kind: "source"; excerpt: SourceExcerpt });

export type EncodedOriginPick = Exclude<OriginPick, { kind: "vocabulary" }>;

export interface RuleIndex {
  rules: ReadonlyMap<number, Merge>;
  lengths: ReadonlyMap<number, number>;
}

export interface InputSpan {
  characterStart: number;
  characterEnd: number;
  byteStart?: number;
  byteEnd?: number;
  enclosingByteStart?: number;
  partial?: boolean;
}

const utf8 = new TextEncoder();

export function pieceLength(graph: RuleIndex, id: number): number {
  if (Number.isInteger(id) && id >= 0 && id < BYTE_COUNT) return 1;
  return graph.lengths.get(id) ?? 0;
}

/** The server returns the rules in learned order, so both operands are already indexed. */
export function buildRuleIndex(merges: Merge[]): RuleIndex {
  const rules = new Map<number, Merge>();
  const lengths = new Map<number, number>();
  const graph = { rules, lengths };
  for (const rule of merges) {
    const id = rule.new.id;
    const left = pieceLength(graph, rule.left.id);
    const right = pieceLength(graph, rule.right.id);
    if (id < BYTE_COUNT || rule.left.id >= id || rule.right.id >= id || !left || !right) continue;
    rules.set(id, rule);
    lengths.set(id, Math.min(Number.MAX_SAFE_INTEGER, left + right));
  }
  return graph;
}

/** Walk a piece left to right with one stack of pending operands. */
function* pieceBytes(graph: RuleIndex, id: number): Generator<number> {
  const pending = [id];
  while (pending.length) {
    const next = pending.pop()!;
    const rule = graph.rules.get(next);
    if (rule) pending.push(rule.right.id, rule.left.id);
    else yield next;
  }
}

export function bytesOf(graph: RuleIndex, id: number, limit: number): Uint8Array {
  const length = Math.min(pieceLength(graph, id), limit);
  const bytes = new Uint8Array(length);
  if (length === 0) return bytes;
  let index = 0;
  for (const byte of pieceBytes(graph, id)) {
    bytes[index++] = byte;
    if (index === length) break;
  }
  return bytes;
}

export function byteHex(bytes: Uint8Array): string {
  return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join(" ");
}

export function literalPiece(token: Token, type: string, graph?: RuleIndex): string | null {
  if (type === "char") return token.id !== 0 && Array.from(token.text).length === 1 ? token.text : null;
  if (type === "word") return token.id !== 0 && token.text && Array.from(token.text).length <= 200 ? token.text : null;
  if (type !== "bpe" || !graph) return null;
  const length = pieceLength(graph, token.id);
  if (length === 0 || length > 800) return null;
  const text = decodeCompleteUtf8(bytesOf(graph, token.id, length));
  return text !== null && Array.from(text).length <= 200 ? text : null;
}

/** Keep previews small even for long saved pieces and long input. */
export function pieceCaption(text: string): string {
  if (text.length <= 64) return text;
  let preview = "";
  let count = 0;
  for (const character of text) {
    if (count++ === 64) return preview + "…";
    preview += character;
  }
  return preview;
}

export function displayPiece(token: Token): Token {
  return { id: token.id, text: pieceCaption(token.text) };
}

export function pieceIsPartial(graph: RuleIndex | undefined, token: Token): boolean {
  // A byte sequence too wide to read here can still be checked against the
  // original input for a selected token, with a bound set by that input.
  if (!graph || !token.text.includes("�")) return false;
  const length = pieceLength(graph, token.id);
  return length > 0 && length <= 800 && decodeCompleteUtf8(bytesOf(graph, token.id, length)) === null;
}

/** Check the answer against the exact submitted text before connecting any positions. */
export function inputSpan(encoded: RevisionEncoded, index: number, type: string, graph?: RuleIndex): InputSpan | null {
  if (!encoded.tokens[index]) return null;
  if (type === "char") {
    const characters = Array.from(encoded.text);
    const unknown = new Set(encoded.unknown);
    if (characters.length !== encoded.tokens.length) return null;
    const matches = encoded.tokens.every((token, i) =>
      unknown.has(i) ? token.id === 0 : token.id !== 0 && token.text === characters[i]);
    return matches ? { characterStart: index, characterEnd: index + 1 } : null;
  }
  if (type === "word") {
    const characters = Array.from(encoded.text);
    const spans = encoded.spans;
    const unknown = new Set(encoded.unknown);
    if (!spans || spans.length !== encoded.tokens.length) return null;
    let at = 0;
    for (const [position, token] of encoded.tokens.entries()) {
      const span = spans[position];
      if (!span || span.start !== at || !Number.isInteger(span.end) ||
          span.end <= at || span.end > characters.length) return null;
      if (unknown.has(position)
        ? token.id !== 0
        : token.id === 0 || token.text !== characters.slice(at, span.end).join("")) return null;
      at = span.end;
    }
    const selected = spans[index];
    return selected && at === characters.length ? { characterStart: selected.start, characterEnd: selected.end } : null;
  }
  if (type !== "bpe" || !graph || encoded.unknown.length) return null;
  const original = utf8.encode(encoded.text);
  let at = 0;
  let byteStart = 0;
  let byteEnd = 0;
  for (const [position, token] of encoded.tokens.entries()) {
    const length = pieceLength(graph, token.id);
    if (!length || length > original.length - at) return null;
    if (position === index) { byteStart = at; byteEnd = at + length; }
    for (const byte of pieceBytes(graph, token.id)) {
      if (original[at++] !== byte) return null;
    }
  }
  if (at !== original.length) return null;

  let characterStart = 0;
  let characterEnd = 0;
  let enclosingByteStart = 0;
  at = 0;
  for (const character of encoded.text) {
    const code = character.codePointAt(0)!;
    at += code <= 0x7f ? 1 : code <= 0x7ff ? 2 : code <= 0xffff ? 3 : 4;
    if (at <= byteStart) {
      characterStart++;
      enclosingByteStart = at;
    }
    characterEnd++;
    if (at >= byteEnd) break;
  }
  const partial = decodeCompleteUtf8(original.subarray(byteStart, byteEnd)) === null;
  return { characterStart, characterEnd, byteStart, byteEnd, enclosingByteStart, partial };
}

export function documentLabel(document: string, dataset: DatasetInfo | undefined, source: number, index: number): string {
  const name = dataset?.sources?.[source]?.label;
  const identity = `Source ${source + 1} · Document ${index + 1}`;
  return name && name !== document ? `${document} · ${name} · ${identity}` : `${document} · ${identity}`;
}
