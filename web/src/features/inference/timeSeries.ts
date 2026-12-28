/**
 * Chart series of repeated timings: per x, the median as a line, and the range as two faint
 * dashed lines of the same colour (fastest and slowest kept repetition), or, below
 * `MIN_TO_COMPARE` kept repetitions, each repetition as a dot with no line and no range.
 */
import type { ChartSeries } from "../../components/LineChart";
import { formatCount } from "../../components/format";
import { median, MIN_TO_COMPARE } from "./timings";

export interface Timed {
  x: number;
  /** Every kept repetition's time at this x. */
  values: number[];
}

/**
 * What the series' parts are called: `each` for a dot when there are too few (a repetition, or a
 * reply for section 8), `low` and `high` for the range's two lines. For a time the lowest is the
 * fastest; for a rate (tokens a second) it is the slowest, so a rate passes its own words.
 */
export interface SeriesWords { each?: string; low?: string; high?: string }

export function timedSeries(name: string, points: Timed[], colour: number,
  { each = "each repetition", low = "fastest", high = "slowest" }: SeriesWords = {}): ChartSeries[] {
  const measured = points.filter(point => point.values.length);
  const fewest = Math.min(...measured.map(point => point.values.length));
  if (!measured.length) return [];
  if (fewest < MIN_TO_COMPARE) {
    return [{ name: `${name}, ${each}`, colour, dots: true, connect: false,
      points: measured.flatMap(point => point.values.map(y => ({ x: point.x, y }))) }];
  }
  return [
    { name: `${name}, median`, colour, dots: true, points: measured.map(point => ({ x: point.x, y: median(point.values) })) },
    { name: `${name}, ${low}`, colour, faint: true, dash: "4 3", points: measured.map(point => ({ x: point.x, y: Math.min(...point.values) })) },
    { name: `${name}, ${high}`, colour, faint: true, dash: "4 3", points: measured.map(point => ({ x: point.x, y: Math.max(...point.values) })) },
  ];
}

/** Whether any of these points has fewer kept repetitions than a range needs. */
export const tooFew = (points: Timed[]) => points.some(point => point.values.length > 0 && point.values.length < MIN_TO_COMPARE);

/** An axis of whole tokens or positions: a tick between two whole numbers is left unlabelled. */
export const wholeTokens = (value: number) => Number.isInteger(value) ? formatCount(value) : "";
