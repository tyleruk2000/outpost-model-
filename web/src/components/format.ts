/** How numbers and times are written on every screen. */

const counts = new Intl.NumberFormat("en-GB");
const ratios = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
const dates = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });

/** A whole number with thousands separators: 12,345. */
export function formatCount(value: number): string {
  return counts.format(value);
}

/**
 * Where a window of training text starts, in words: the saved stream offset is the
 * number of tokens of the training split before the window's first token.
 */
export function windowStart(start: number | null | undefined): string {
  if (start === null || start === undefined) return "where this window starts was not recorded";
  if (start === 0) return "this window starts at the first token of the training split";
  return `this window starts ${formatCount(start)} ${start === 1 ? "token" : "tokens"} into the training split`;
}

const rates = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3, maximumFractionDigits: 20, useGrouping: false });

/**
 * A learning rate as a plain decimal to three significant figures, never with an
 * exponent: 0.0003, 0.000667, 0.003. Every screen writes learning rates this way, so
 * the text beside a chart reads like its axis. With `exact`, every digit of the recorded
 * value is kept (0.00029999999, 0.000000125), for tables of raw readings.
 */
export function formatLearningRate(value: number, { exact = false } = {}): string {
  if (!exact) return rates.format(value);
  // JavaScript's shortest round-trip digits, moved past the exponent by hand: toFixed
  // stops at 100 places and would drop the digits of a smaller number.
  const written = String(Number(value));
  const parts = /^(-?)(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(written);
  if (!parts) return written;
  const [, sign, lead, rest = "", power] = parts;
  const digits = lead! + rest, shift = Number(power);
  return sign + (shift < 0 ? `0.${"0".repeat(-shift - 1)}${digits}` : digits.padEnd(shift + 1, "0"));
}

const readings = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3, maximumFractionDigits: 1, roundingPriority: "morePrecision" });

/**
 * A measured reading (seconds, MiB, a percentage) to three significant figures, but never
 * fewer digits than one decimal place gives, so a whole number keeps every digit:
 * 0.239, 52.1, 2, 1,234.6.
 */
export function formatReading(value: number): string {
  return readings.format(value);
}

/**
 * How many digits a number keeps: at most `digits` decimal places (and at least
 * `minDigits`), or, with `significant`, that many significant figures. Each screen names
 * its own, so the digits a lesson depends on stay as they were measured.
 */
export interface Digits {
  digits?: number;
  minDigits?: number;
  significant?: number;
}

const numberFormats = new Map<string, Intl.NumberFormat>();

function numberFormat(style: "decimal" | "percent", { digits, minDigits, significant }: Digits): Intl.NumberFormat {
  const key = `${style}|${digits}|${minDigits}|${significant}`;
  let format = numberFormats.get(key);
  if (!format) {
    format = new Intl.NumberFormat("en-GB", significant === undefined
      ? { style, maximumFractionDigits: digits ?? minDigits ?? 0, minimumFractionDigits: minDigits ?? 0 }
      : { style, maximumSignificantDigits: significant });
    numberFormats.set(key, format);
  }
  return format;
}

/**
 * A number with thousands separators and the digits asked for: `formatNumber(1234.567,
 * { digits: 2 })` is "1,234.57", `{ digits: 3, minDigits: 3 }` writes 0.5 as "0.500",
 * `{ significant: 3 }` writes 0.012345 as "0.0123". With no digits named, a whole number.
 */
export function formatNumber(value: number, digits: Digits = {}): string {
  return numberFormat("decimal", digits).format(value);
}

/**
 * A share (0.125 is an eighth) as a percentage, with the digits asked for:
 * `formatPercent(0.12345, { digits: 2 })` is "12.35%", `{ significant: 3 }` "12.3%".
 * With no digits named, a whole percentage.
 */
export function formatPercent(share: number, digits: Digits = {}): string {
  return numberFormat("percent", digits).format(share);
}

/**
 * A measured duration, recorded in `unit`, written in milliseconds under a second and in
 * seconds from a second, to at most `digits` decimal places (3 unless named):
 * `formatDuration(250, "ms")` is "250 ms", `formatDuration(1234.5, "ms")` "1.235 s". With
 * `as`, always in that unit: `formatDuration(5_000_000_000, "ns", { as: "ms", digits: 0 })`
 * is "5,000 ms", as Ollama's nanosecond timings are shown beside its own field names.
 */
export function formatDuration(value: number, unit: "ns" | "ms" | "s", { digits = 3, as }: { digits?: number; as?: "ms" | "s" } = {}): string {
  const ms = unit === "ms" ? value : unit === "s" ? value * 1000 : value / 1e6;
  const seconds = as ? as === "s" : ms >= 1000;
  // Each value is divided once from the unit it was recorded in, so no digit is lost on the way.
  const shown = seconds ? (unit === "s" ? value : unit === "ms" ? value / 1000 : value / 1e9) : ms;
  return `${formatNumber(shown, { digits })} ${seconds ? "s" : "ms"}`;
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

const times = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" });

/** A server timestamp (ISO 8601) as a local time of day: 14:05:09; the text itself if it cannot be read. */
export function formatTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : times.format(date);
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
 * bytes, as disks and macOS count): "1.2 GB", "512 MB", one decimal under 10 MB
 * ("4.2 MB", so small runs are told apart), kilobytes under a megabyte ("431 kB",
 * "4.2 kB" under 10 kB), and bytes under a kilobyte.
 *
 * The unit is chosen by the value as it will be written, so 999,999 bytes, which
 * rounds to 1,000 kB, is written "1.0 MB".
 *
 * With `unit`, always in that unit with exactly `digits` decimal places, for a table
 * whose rows are compared digit by digit: `formatBytes(4_683_000_000, { unit: "GB",
 * digits: 2 })` is "4.68 GB".
 */
export function formatBytes(bytes: number, { unit, digits = 1 }: { unit?: "GB" | "MB"; digits?: number } = {}): string {
  if (unit) return `${formatNumber(bytes / (unit === "GB" ? 1e9 : 1e6), { digits, minDigits: digits })} ${unit}`;
  const scaled = (divisor: number) => (bytes / divisor >= 10 ? Math.round(bytes / divisor) : Math.round((bytes / divisor) * 10) / 10);
  if (bytes >= 1e9) return `${sizes.format(bytes / 1e9)} GB`;
  if (scaled(1e6) >= 10) return `${wholeSizes.format(bytes / 1e6)} MB`;
  if (bytes >= 1e6 || scaled(1e3) >= 1000) return `${sizes.format(bytes / 1e6)} MB`;
  if (bytes >= 1e4 || scaled(1e3) >= 10) return `${wholeSizes.format(bytes / 1e3)} kB`;
  if (bytes >= 1e3) return `${sizes.format(bytes / 1e3)} kB`;
  return `${wholeSizes.format(bytes)} ${bytes === 1 ? "byte" : "bytes"}`;
}

/** The unit to draw a chart of byte counts up to `largest` in: GB from a gigabyte, MB below. */
export function byteUnit(largest: number): { unit: "GB" | "MB"; divisor: number } {
  return largest >= 1e9 ? { unit: "GB", divisor: 1e9 } : { unit: "MB", divisor: 1e6 };
}

const utf8 = new TextEncoder();

/**
 * The length of `text` in UTF-8 bytes, as the server counts a text limit
 * (`server/modellab/text_limits.py utf8_length`): 1 byte for a plain English letter,
 * 2 to 4 for others ("é" 2, "あ" 3, "🙂" 4).
 */
export function utf8Length(text: string): number {
  return utf8.encode(text).byteLength;
}
