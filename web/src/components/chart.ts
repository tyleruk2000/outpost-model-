/**
 * The arithmetic behind the charts: round tick values, thinning a long series for
 * display, and finding the point nearest a position. No drawing here.
 */

export interface Point {
  x: number;
  y: number;
}

/** Rounds away the binary noise of sums like 0.1 * 3, so ticks read as written. */
function tidy(value: number): number {
  return Number.parseFloat(value.toPrecision(12));
}

/**
 * Round values from `min` to `max` at a step of 1, 2 or 5 times a power of ten, the
 * smallest such step that gives no more than `count + 2` intervals.
 */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (max <= min) return [tidy(min)];
  const span = max - min;
  let magnitude = 10 ** Math.floor(Math.log10(span / (count + 2)));
  let step = magnitude;
  for (;;) {
    const found = [1, 2, 5].map((factor) => factor * magnitude).find((candidate) => span / candidate <= count + 2);
    if (found !== undefined) {
      step = found;
      break;
    }
    magnitude *= 10;
  }
  const ticks: number[] = [];
  const first = Math.ceil(min / step - 1e-9);
  const last = Math.floor(max / step + 1e-9);
  for (let i = first; i <= last; i++) ticks.push(tidy(i * step));
  return ticks;
}

/**
 * Ticks for a logarithmic axis: powers of ten when the range spans a decade or more
 * (with 2 and 5 between them when there are few), round linear values inside one.
 */
export function logTicks(min: number, max: number): number[] {
  if (!(min > 0) || !(max > 0)) return [];
  if (max / min < 10) return niceTicks(min, max, 5);
  const ticks = (factors: number[]) => {
    const found: number[] = [];
    for (let power = Math.floor(Math.log10(min)); power <= Math.ceil(Math.log10(max)); power++) {
      for (const factor of factors) {
        const value = tidy(factor * 10 ** power);
        if (value >= min && value <= max) found.push(value);
      }
    }
    return found;
  };
  const decades = ticks([1]);
  return decades.length >= 3 ? decades : ticks([1, 2, 5]);
}

/**
 * At most about `buckets * 2` points of `points` (sorted by x) for drawing: in each
 * run of neighbouring points, the lowest and the highest, so a spike is never
 * smoothed away. The first and last points are always kept. The data itself is
 * untouched: only what is drawn is thinned.
 */
export function downsample<P extends Point>(points: P[], buckets: number): P[] {
  if (points.length <= buckets * 2 + 2) return points;
  const size = Math.ceil(points.length / buckets);
  const kept: P[] = [points[0] as P];
  const keep = (point: P) => {
    if (point.x > (kept[kept.length - 1] as P).x) kept.push(point);
  };
  for (let start = 1; start < points.length - 1; start += size) {
    const end = Math.min(start + size, points.length - 1);
    let low = start;
    let high = start;
    for (let i = start + 1; i < end; i++) {
      if ((points[i] as P).y < (points[low] as P).y) low = i;
      if ((points[i] as P).y > (points[high] as P).y) high = i;
    }
    // In the order they come, so the line still runs left to right.
    keep(points[Math.min(low, high)] as P);
    keep(points[Math.max(low, high)] as P);
  }
  keep(points[points.length - 1] as P);
  return kept;
}

/** The index of the point (sorted by x) whose x is nearest `x`, or -1 if there are none. */
export function nearestIndex(points: { x: number }[], x: number): number {
  if (points.length === 0) return -1;
  let low = 0;
  let high = points.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if ((points[middle] as { x: number }).x <= x) low = middle;
    else high = middle;
  }
  const lowX = (points[low] as { x: number }).x;
  const highX = (points[high] as { x: number }).x;
  return Math.abs(x - lowX) <= Math.abs(highX - x) ? low : high;
}

const compact = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3 });
const exponent = new Intl.NumberFormat("en-GB", { notation: "scientific", maximumSignificantDigits: 2 });

/** A value for an axis tick or a readout: three significant figures, scientific when tiny or huge. */
export function formatValue(value: number): string {
  if (value === 0) return "0";
  const size = Math.abs(value);
  if (size < 1e-3 || size >= 1e6) return exponent.format(value).toLowerCase();
  return compact.format(value);
}
