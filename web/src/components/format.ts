/** How numbers and times are written on every screen. */

const counts = new Intl.NumberFormat("en-GB");
const ratios = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
const dates = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });

/** A whole number with thousands separators: 12,345. */
export function formatCount(value: number): string {
  return counts.format(value);
}

/** A ratio to two decimal places: 3.25. */
export function formatRatio(value: number): string {
  return ratios.format(value);
}

/** A server timestamp (ISO 8601) as a short local date and time; the text itself if it cannot be read. */
export function formatDate(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : dates.format(date);
}

/** The length of `text` in characters (code points), as the server's `len()` counts it. */
export function charCount(text: string): number {
  let count = 0;
  for (const _ of text) count++;
  return count;
}

/** A probability to a tenth of a percent: 12.3%; under 0.05% (but not 0) as "<0.1%". */
export function formatProbability(prob: number): string {
  if (prob > 0 && prob < 0.0005) return "<0.1%";
  return `${(prob * 100).toFixed(1)}%`;
}

const sizes = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const wholeSizes = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

/**
 * Bytes as a person reads them, in decimal units (a gigabyte is a thousand million
 * bytes, as disks and macOS count): "512 MB", "1.2 GB". Under a megabyte, "0.4 MB".
 */
export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${sizes.format(bytes / 1e9)} GB`;
  if (bytes >= 1e6) return `${wholeSizes.format(bytes / 1e6)} MB`;
  return `${sizes.format(bytes / 1e6)} MB`;
}

/** The unit to draw a chart of byte counts up to `largest` in: GB from a gigabyte, MB below. */
export function byteUnit(largest: number): { unit: "GB" | "MB"; divisor: number } {
  return largest >= 1e9 ? { unit: "GB", divisor: 1e9 } : { unit: "MB", divisor: 1e6 };
}
