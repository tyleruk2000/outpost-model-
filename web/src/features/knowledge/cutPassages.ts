/**
 * The server's cutting rule (server/modellab/knowledge/chunks.py `_cut`), for a picture drawn before any
 * preview. Positions count Unicode code points, as Python's do. Tests compare it with the server's own cuts.
 */
export type Boundary = "paragraph" | "whitespace" | "hard_limit" | "record_end";
export type Cut = { start: number; end: number; boundary: Boundary; text: string };

// Python's str.isspace, which differs from JavaScript's \s (U+001C to U+001F and U+0085 are spaces, U+FEFF is not).
const space = /^[\t\n\v\f\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]$/u;

/** Length of a `(?:\r?\n){2,}` match starting at `at`, within `[at, limit)`, or 0. */
function paragraphBreak(text: string[], at: number, limit: number): number {
  let i = at;
  let breaks = 0;
  for (;;) {
    if (text[i] === "\n" && i < limit) { i += 1; breaks += 1; }
    else if (text[i] === "\r" && text[i + 1] === "\n" && i + 1 < limit) { i += 2; breaks += 1; }
    else break;
  }
  return breaks >= 2 ? i - at : 0;
}

export function cut(text: string[], start: number, size: number): [number, Boundary] {
  const end = start + size;
  if (end >= text.length) return [text.length, "record_end"];
  const lower = end - Math.floor(size / 4);
  let paragraph: number | null = null;
  for (let i = Math.max(lower - 4, start); i < end;) {
    const length = paragraphBreak(text, i, end);
    if (length) {
      if (i + length >= lower) paragraph = i + length;
      i += length;
    } else i += 1;
  }
  if (paragraph !== null) return [paragraph, "paragraph"];
  for (let edge = end; edge >= lower; edge--) if (space.test(text[edge - 1] ?? "")) return [edge, "whitespace"];
  return [end, "hard_limit"];
}

/** The first passage and, when the text is long enough, the next one, which starts `overlap` characters before the first cut. */
export function firstTwoPassages(value: string, size: number, overlap: number): { first: Cut; second?: Cut } {
  const text = Array.from(value);
  const piece = (start: number, end: number, boundary: Boundary): Cut => ({ start, end, boundary, text: text.slice(start, end).join("") });
  const [end, boundary] = cut(text, 0, size);
  const first = piece(0, end, boundary);
  if (end === text.length) return { first };
  const start = end - overlap;
  const [next, why] = cut(text, start, size);
  return { first, second: piece(start, next, why) };
}
