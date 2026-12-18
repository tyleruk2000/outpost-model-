/**
 * "N of M bytes" under a text field whose server limit is in UTF-8 bytes (lab-15p).
 * The page counts what the server counts (`utf8Length`), so text the field takes is
 * text the server takes; over the limit, it says by how much, and the screen waits.
 */

import type { TextLimit } from "../api/limits";
import { charCount, formatCount, utf8Length } from "./format";

/** Why `text` is over `limit`, or null when it fits. */
export function textLimitProblem(text: string, limit: TextLimit): string | null {
  const bytes = utf8Length(text);
  if (bytes > limit.bytes) {
    return `Shorten it by ${formatCount(bytes - limit.bytes)} ${bytes - limit.bytes === 1 ? "byte" : "bytes"}: the server takes up to ${formatCount(limit.bytes)} bytes. A letter outside plain English takes 2 to 4 bytes.`;
  }
  // Counted only where the server counts characters too (pasted text can be 50 MB).
  const characters = limit.characters === null ? 0 : charCount(text);
  if (limit.characters !== null && characters > limit.characters) {
    return `Shorten it by ${formatCount(characters - limit.characters)} ${characters - limit.characters === 1 ? "character" : "characters"}: the server takes up to ${formatCount(limit.characters)} characters.`;
  }
  return null;
}

/** Whether `text` fits `limit`, as the server counts it. */
export function fitsTextLimit(text: string, limit: TextLimit): boolean {
  return textLimitProblem(text, limit) === null;
}

/** The count, and the problem when over; give the field `aria-describedby={id}`. */
export function TextLimitNote({ id, text, limit }: { id: string; text: string; limit: TextLimit }) {
  const problem = textLimitProblem(text, limit);
  const count = `${formatCount(utf8Length(text))} of ${formatCount(limit.bytes)} bytes`;
  const characters = limit.characters === null ? "" : `, ${formatCount(charCount(text))} of ${formatCount(limit.characters)} characters`;
  return <span className="field__help" id={id} role={problem ? "alert" : undefined}>
    {count}{characters}{problem ? `. ${problem}` : ""}
  </span>;
}
