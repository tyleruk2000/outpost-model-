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
