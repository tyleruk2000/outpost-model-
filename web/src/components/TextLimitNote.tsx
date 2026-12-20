/**
 * "N of M bytes" under a text field whose server limit is in UTF-8 bytes (lab-15p).
 * The page counts what the server counts (`utf8Length`), so text the field takes is
 * text the server takes; over the limit, it says by how much, and the screen waits.
 */

import type { TextLimit } from "../api/limits";
import { charCount, formatCount, utf8Length } from "./format";

/** A text's size as the server counts it against `limit`: characters only where it counts them. */
export interface TextMeasure {
  bytes: number;
  characters: number | null;
}

/**
 * Measure `text` once. A field that may hold megabytes (pasted text can be 50 MB)
 * measures with this and passes the result to `measuredProblem` and `TextLimitNote`,
 * rather than measuring again for each (lab-ebu).
 */
export function measureText(text: string, limit: TextLimit): TextMeasure {
  return { bytes: utf8Length(text), characters: limit.characters === null ? null : charCount(text) };
}

/** Why a text of this measure is over `limit`, or null when it fits. */
export function measuredProblem(measure: TextMeasure, limit: TextLimit): string | null {
  const { bytes, characters } = measure;
  if (bytes > limit.bytes) {
    return `Shorten it by ${formatCount(bytes - limit.bytes)} ${bytes - limit.bytes === 1 ? "byte" : "bytes"}: the server takes up to ${formatCount(limit.bytes)} bytes. A letter outside plain English takes 2 to 4 bytes.`;
  }
  if (limit.characters !== null && characters !== null && characters > limit.characters) {
    return `Shorten it by ${formatCount(characters - limit.characters)} ${characters - limit.characters === 1 ? "character" : "characters"}: the server takes up to ${formatCount(limit.characters)} characters.`;
  }
  return null;
}

/** Why `text` is over `limit`, or null when it fits. */
export function textLimitProblem(text: string, limit: TextLimit): string | null {
  return measuredProblem(measureText(text, limit), limit);
}

/** Whether `text` fits `limit`, as the server counts it. */
export function fitsTextLimit(text: string, limit: TextLimit): boolean {
  return textLimitProblem(text, limit) === null;
}

/**
 * The count, and the problem when over; give the field `aria-describedby={id}`.
 * Pass `text` to have it measured here, or a `measured` result from `measureText`.
 */
export function TextLimitNote({ id, limit, ...given }: { id: string; limit: TextLimit } & ({ text: string } | { measured: TextMeasure })) {
  const measure = "measured" in given ? given.measured : measureText(given.text, limit);
  const problem = measuredProblem(measure, limit);
  const count = `${formatCount(measure.bytes)} of ${formatCount(limit.bytes)} bytes`;
  const characters = limit.characters === null || measure.characters === null ? "" : `, ${formatCount(measure.characters)} of ${formatCount(limit.characters)} characters`;
  return <span className="field__help" id={id} role={problem ? "alert" : undefined}>
    {count}{characters}{problem ? `. ${problem}` : ""}
  </span>;
}
