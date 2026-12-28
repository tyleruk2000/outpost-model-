/**
 * A pass rate as inline text, not a chart: "21 of 40 cases (95% interval 0.37 to 0.67,
 * for cases drawn the same way)". The counts are always shown; the interval only when
 * the shared rule allows it (`rate` in `passRateStats.ts`), and otherwise the reason in
 * words. The sentences are `passRateWords.ts`'s.
 *
 * `interval` is the server's, when it sent one; without it the interval is this page's
 * own `wilson`, which gives the server's values (both are tested on the same known
 * values). The component computes nothing else.
 *
 * With `explain` (the default) the interval's name links to the evaluation lesson's
 * section 3 (`/evaluation/noise`, "One pass rate and the range it could move in"), which
 * shows the interval built from a set's own results; that page and its glossary entry
 * (Confidence interval) say what the interval does and does not cover.
 */

import { Link } from "react-router";
import type { Unit } from "./passRateStats";
import { afterCount, passRateWords, type SentInterval } from "./passRateWords";

export interface PassRateProps {
  right: number;
  total: number;
  unit: Unit;
  /** What one unit is, in the singular: "case", "run of this task", "problem". */
  of: string;
  /** The server's interval, when it sent one. */
  interval?: SentInterval;
  /** Link the interval's name to its explanation (default true). */
  explain?: boolean;
  /** A table's row: the range without what it covers, which the table's `intervalNote` says once. */
  brief?: boolean;
}

/** Where the interval's name leads: the lesson section that builds it from a set's own results. */
const NOISE = "/evaluation/noise";

export function PassRate({ right, total, unit, of, interval, explain = true, brief = false }: PassRateProps) {
  const words = passRateWords(right, total, unit, of, interval, { brief });
  if (!words.interval) return <span className="pass-rate">{words.count}{afterCount(words)}</span>;
  const name = explain ? <Link to={NOISE}>{words.interval.name}</Link> : words.interval.name;
  return <span className="pass-rate">{words.count} ({name} {words.interval.range})</span>;
}
