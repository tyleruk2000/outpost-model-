/**
 * The web twin of `wilson` and `rate` in `server/modellab/evaluation/stats.py` (the
 * evaluation lesson's design, "The shared pass-rate component"), and nothing more: every
 * other statistic is computed on the server and sent. Both sides are tested against the
 * same known values (`passRateKnownValues.json`, a copy of the server's
 * `known_values.json`), so a screen that has only counts gets the server's interval.
 *
 * The design called this file `passRate.ts`. Beside `PassRate.tsx` that name differs
 * only in case and extension, and on a Mac's case-insensitive disk an import of
 * "./PassRate" found this file instead of the component; so it is named after the
 * server module it mirrors.
 *
 * The shared rule for when an interval may be shown, in the order it is applied:
 * nothing scored (n = 0), the same request repeated (never an interval), fewer than
 * `MIN_N` units. Otherwise the Wilson interval is shown.
 */

/** What one unit is: a different case, one seed of one task, or one request sent again. */
export type Unit = "cases" | "seeds" | "same-request";

/** The shared rule: an interval is shown from this many units. */
export const MIN_N = 5;

/** The two-sided 95% normal quantile, as the server's `NormalDist().inv_cdf(0.975)`. */
export const Z95 = 1.959963984540054;

export type RateReason = "nothing-scored" | "too-few" | "same-request";

export type PairedVerdict = "a-more" | "b-more" | "cannot-tell" | "edge" | "too-few" | "same-request";

/**
 * Two settings on the same units, as the server's `stats.paired` sends it (its dataclass
 * as JSON). The web computes none of it: a screen draws it with `pairedRow` and words its
 * verdict with `pairedWords`. `low`, `high` and `p_exact` are null when `shown` is false.
 */
export interface Paired {
  n: number;
  both_right: number;
  only_a: number;
  only_b: number;
  both_wrong: number;
  /** (only_a − only_b) / n; null when n is 0. */
  difference: number | null;
  low: number | null;
  high: number | null;
  p_exact: number | null;
  shown: boolean;
  verdict: PairedVerdict;
  method: string;
}

export interface Rate {
  k: number;
  n: number;
  unit: Unit;
  /** k / n; null when nothing was scored. */
  rate: number | null;
  /** The interval's ends; null when it may not be shown. */
  low: number | null;
  high: number | null;
  shown: boolean;
  reason: RateReason | null;
}

function checkCounts(k: number, n: number, least: number): void {
  if (!Number.isInteger(n) || n < least || !Number.isInteger(k) || k < 0 || k > n) {
    throw new RangeError(`${k} of ${n} is not a count of right outcomes: k must be a whole number from 0 to n, and n at least ${least}`);
  }
}

/**
 * The Wilson score interval at 95% for k right of n, clamped to [0, 1]: centre
 * (p + z²/2n)/(1 + z²/n), half-width z·√(p(1−p)/n + z²/4n²)/(1 + z²/n). At k = 0 and
 * k = n the ends are 0 and 1 exactly. RangeError if n < 1 or k is not in 0..n.
 */
export function wilson(k: number, n: number): { low: number; high: number } {
  checkCounts(k, n, 1);
  const p = k / n;
  const z2 = Z95 * Z95;
  const scale = 1 + z2 / n;
  const centre = (p + z2 / (2 * n)) / scale;
  const half = (Z95 * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / scale;
  return {
    low: k === 0 ? 0 : Math.max(0, centre - half),
    high: k === n ? 1 : Math.min(1, centre + half),
  };
}

/** A pass rate with the shared rule's verdict on its interval. RangeError if k is not in 0..n. */
export function rate(k: number, n: number, unit: Unit): Rate {
  checkCounts(k, n, 0);
  const base = { k, n, unit, low: null, high: null, shown: false };
  if (n === 0) return { ...base, rate: null, reason: "nothing-scored" };
  if (unit === "same-request") return { ...base, rate: k / n, reason: "same-request" };
  if (n < MIN_N) return { ...base, rate: k / n, reason: "too-few" };
  return { ...base, rate: k / n, ...wilson(k, n), shown: true, reason: null };
}
