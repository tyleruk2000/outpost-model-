/**
 * The byte-pair encoder, again, in the browser: the same algorithm as the server's
 * `BPETokeniser.encode` (`server/modellab/tokenisers/bpe.py`), so the merge replay can
 * re-tokenise text with only the first N merges without asking the server each time.
 *
 * Text becomes UTF-8 bytes (ids 0-255), cut into the same chunks the server uses; in
 * each chunk the earliest-learned merge among the pairs present is applied, again and
 * again, until no learned merge applies. Merge number i makes the token 256 + i.
 */

import type { Merge, Token } from "../../api/types";

/** Ids 0 to 255 are the bytes themselves; learned tokens start here. */
export const BYTE_COUNT = 256;

/*
 * Python's `\s` for `str` patterns, spelled out: JavaScript's `\s` differs (it lacks
 * U+001C-U+001F and U+0085, and adds U+FEFF), and a different set of whitespace would
 * cut some texts into different chunks than the server does.
 */
const WHITESPACE = "\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";

/**
 * The server's `CHUNK_PATTERN` (`r" ?\S+|\s"`): a run of non-space characters with at
 * most one space in front, or a single whitespace character. Merges never cross chunks.
 */
const CHUNK_PATTERN = new RegExp(` ?[^${WHITESPACE}]+|[${WHITESPACE}]`, "gu");

/** Cut `text` into the chunks the server trains and encodes in. Joining them gives `text` back. */
export function chunks(text: string): string[] {
  return text.match(CHUNK_PATTERN) ?? [];
}

const utf8 = new TextEncoder();
// Not fatal: bytes that are not valid UTF-8 on their own (half a character) become
// "\ufffd", as the server's `decode("utf-8", errors="replace")` does. `ignoreBOM`
// keeps a leading byte-order mark (EF BB BF) as the character U+FEFF: by default the
// decoder silently drops it, where Python's "utf-8" codec keeps it.
const textOf = new TextDecoder("utf-8", { ignoreBOM: true });

/** One number for a pair of ids, for the lookup table. Ids stay well below 2**16. */
function pairKey(left: number, right: number): number {
  return left * 65536 + right;
}

/**
 * `ids` with every occurrence of the pair (`left`, `right`), read left to right,
 * replaced by `newId`; the server's `_merge_pair`. In [a, a, a] the pair (a, a) is
 * merged once, since the middle `a` cannot belong to two tokens.
 */
function mergePair(ids: number[], left: number, right: number, newId: number): number[] {
  const merged: number[] = [];
  let position = 0;
  while (position < ids.length) {
    if (position + 1 < ids.length && ids[position] === left && ids[position + 1] === right) {
      merged.push(newId);
      position += 2; // both halves are used up
    } else {
      merged.push(ids[position] as number);
      position += 1;
    }
  }
  return merged;
}

/**
 * The ids of `text` using only the first `limit` merges (all of them if left out).
 *
 * With every merge this gives the same ids as the server's `/encode`.
 */
export function encode(text: string, merges: Merge[], limit = merges.length): number[] {
  // Which merge each pair would become; its index is also when it was learned.
  const learned = new Map<number, Merge>();
  for (const merge of merges.slice(0, limit)) learned.set(pairKey(merge.left.id, merge.right.id), merge);

  const ids: number[] = [];
  for (const chunk of chunks(text)) {
    let chunkIds = Array.from(utf8.encode(chunk));
    while (chunkIds.length >= 2) {
      // The pair in this chunk that was learned first; pairs never learned do not count.
      let first: Merge | undefined;
      for (let i = 0; i + 1 < chunkIds.length; i++) {
        const merge = learned.get(pairKey(chunkIds[i] as number, chunkIds[i + 1] as number));
        if (merge && (!first || merge.index < first.index)) first = merge;
      }
      if (!first) break; // no learned merge applies to this chunk any more
      chunkIds = mergePair(chunkIds, first.left.id, first.right.id, first.new.id);
    }
    ids.push(...chunkIds);
  }
  return ids;
}

/** The bytes each id stands for: the 256 single bytes, then each merge's two halves joined. */
export function tokenBytes(merges: Merge[]): Uint8Array[] {
  const vocab: Uint8Array[] = [];
  for (let byte = 0; byte < BYTE_COUNT; byte++) vocab.push(Uint8Array.of(byte));
  for (const merge of merges) {
    const left = vocab[merge.left.id] ?? new Uint8Array();
    const right = vocab[merge.right.id] ?? new Uint8Array();
    const joined = new Uint8Array(left.length + right.length);
    joined.set(left);
    joined.set(right, left.length);
    vocab[merge.new.id] = joined;
  }
  return vocab;
}

/** The text of a token's bytes as the server shows it: half a character becomes "\ufffd". */
export function bytesText(bytes: Uint8Array): string {
  return textOf.decode(bytes);
}

/** `text` as tokens, using only the first `limit` merges; `vocab` from `tokenBytes` saves rebuilding it. */
export function replayTokens(text: string, merges: Merge[], limit: number, vocab = tokenBytes(merges)): Token[] {
  return encode(text, merges, limit).map((id) => ({ id, text: bytesText(vocab[id] ?? new Uint8Array()) }));
}
