/**
 * Checking a typed number against a limit the server reports (`api/limits.ts`), with a
 * plain message instead of a silent clamp (lab-koq). Whole numbers are compared exactly,
 * even beyond 2^53 − 1, where the server sends the limit as a string.
 */

import type { Limit, LimitNumber } from "../api/limits";

const whole = new Intl.NumberFormat("en-GB");
const decimal = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 20, useGrouping: false });

/** A limit's number as a screen writes it: 9,223,372,036,854,775,807 or 0.0001. */
export function formatLimit(value: LimitNumber): string {
  if (typeof value === "string") return whole.format(BigInt(value));
  return Number.isInteger(value) ? whole.format(value) : decimal.format(value);
}

/** The limit as a range in words: "from 0 to 100", or "0 or more". */
export function describeLimit(limit: Pick<Limit, "minimum" | "maximum">, maximum: LimitNumber | null = limit.maximum): string {
  return maximum === null ? `${formatLimit(limit.minimum)} or more` : `from ${formatLimit(limit.minimum)} to ${formatLimit(maximum)}`;
}

/** The smaller of two limits' numbers, exactly. */
export function smaller(a: LimitNumber | null, b: LimitNumber | null): LimitNumber | null {
  if (a === null) return b;
  if (b === null) return a;
  return compare(a, b) <= 0 ? a : b;
}

/** -1, 0 or 1 as `a` is less than, equal to or greater than `b`. Exact for whole numbers. */
export function compare(a: LimitNumber, b: LimitNumber): number {
  const exact = (value: LimitNumber) => (typeof value === "string" || Number.isInteger(value) ? BigInt(value) : null);
  const left = exact(a);
  const right = exact(b);
  if (left !== null && right !== null) return left < right ? -1 : left > right ? 1 : 0;
  const x = Number(a);
  const y = Number(b);
  return x < y ? -1 : x > y ? 1 : 0;
}

export type Checked = { ok: true; value: number } | { ok: false; problem: string };

export interface CheckOptions {
  /** The setting's name in a sentence, lower case: "temperature", "seed". */
  name: string;
  /**
   * A lower ceiling the page itself needs, with the reason, for a whole number it must
   * count on from exactly: the server's maximum still applies.
   */
  pageMaximum?: { value: number; reason: string };
  /** The same, below: the most negative whole number the page can hold exactly. */
  pageMinimum?: { value: number; reason: string };
}

/**
 * Whether `text` is a number `limit` allows. The value is a JS number, so a whole
 * number the page must hold exactly is refused above 2^53 − 1 by `pageMaximum`.
 */
export function checkNumber(text: string, limit: Limit, { name, pageMaximum, pageMinimum }: CheckOptions): Checked {
  const trimmed = text.trim();
  const lowest = pageMinimum && compare(pageMinimum.value, limit.minimum) > 0 ? pageMinimum.value : limit.minimum;
  const range = describeLimit({ minimum: lowest, maximum: limit.maximum }, smaller(limit.maximum, pageMaximum?.value ?? null));
  const article = /^[aeiou]/i.test(name) ? "an" : "a";
  if (trimmed === "") return { ok: false, problem: `Enter ${article} ${name} ${range}.` };
  const value = Number(trimmed);
  if (!Number.isFinite(value)) return { ok: false, problem: `Enter ${article} ${name} as a number ${range}.` };
  if (limit.whole && !/^-?\d+$/.test(trimmed)) return { ok: false, problem: `Enter a whole number ${range} for the ${name}.` };
  const typed: LimitNumber = limit.whole ? trimmed.replace(/^(-?)0+(?=\d)/, "$1") : value;
  const low = compare(typed, limit.minimum) < 0;
  const high = limit.maximum !== null && compare(typed, limit.maximum) > 0;
  if (low || high) return { ok: false, problem: `The ${name} must be ${range}; the server refuses ${formatLimit(typed)}.` };
  if (pageMaximum && compare(typed, pageMaximum.value) > 0) {
    return { ok: false, problem: `This page takes a ${name} up to ${formatLimit(pageMaximum.value)}: ${pageMaximum.reason}` };
  }
  if (pageMinimum && compare(typed, pageMinimum.value) < 0) {
    return { ok: false, problem: `This page takes a ${name} down to ${formatLimit(pageMinimum.value)}: ${pageMinimum.reason}` };
  }
  return { ok: true, value };
}
