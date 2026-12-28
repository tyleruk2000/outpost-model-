/**
 * The fixed sentences of the shared pass-rate display, by unit, reason and paired
 * verdict: the only place they are written (the evaluation lesson's design, "The shared
 * pass-rate component" and "The rule for when no interval may be shown"). A screen
 * chooses a sentence from the numbers the server sent (`Rate.reason`, `Paired.verdict`);
 * it never writes its own reading of an interval.
 *
 * The wording rules: never "significant" or "better"; each sentence says what the
 * numbers are and what they do not show; rates to two decimals, counts always.
 */

import { MIN_N, type Paired, type PairedVerdict, rate, type RateReason, type Unit } from "./passRateStats";

const MINUS = "−";

/** A rate, or an end of its interval, to two decimals: "0.37". */
export function formatRate(value: number): string {
  const text = value.toFixed(2);
  return text === "-0.00" ? "0.00" : text;
}

/** A difference between two rates, with its sign and a true minus: "+0.10", "−0.02", "0.00". */
export function formatDifference(value: number): string {
  const size = Math.abs(value).toFixed(2);
  if (size === "0.00") return size;
  return `${value > 0 ? "+" : MINUS}${size}`;
}

/** What one unit is, for `count` of them: the first word takes the plural ("runs of this task"). */
export function plural(of: string, count: number): string {
  if (count === 1) return of;
  const [first = "", ...rest] = of.split(" ");
  let many: string;
  if (/[^aeiou]y$/.test(first)) many = `${first.slice(0, -1)}ies`;
  else if (/(s|x|z|ch|sh)$/.test(first)) many = `${first}es`;
  else many = `${first}s`;
  return [many, ...rest].join(" ");
}

/** The interval the server sent, when it sent one. */
export interface SentInterval {
  low: number;
  high: number;
  method: string;
}

/** A pass rate in words, in pieces, so a screen can link the interval's name to its glossary entry. */
export interface PassRateWords {
  /** "21 of 40 cases", or "Nothing scored yet". */
  count: string;
  /** The interval's name and its range with what it covers; null when none may be shown. */
  interval: { name: string; range: string } | null;
  /** Said after the count: why there is no interval, or what the interval does not cover. */
  after: string | null;
}

/** What an interval of this unit covers, after its range. */
function covers(unit: Unit, of: string): string {
  if (unit === "seeds") return "for this task at these settings; it says nothing about other tasks";
  return `for ${plural(of, 2)} drawn the same way`;
}

/** The reason there is no interval, after the count (lower case: it follows a count). */
function reasonClause(reason: RateReason, of: string): string {
  if (reason === "too-few") return `no interval is shown below ${MIN_N} ${plural(of, MIN_N)}`;
  if (reason === "same-request") return "no interval, because nothing says what an interval over repeats of one request would cover";
  return "nothing scored yet";
}

/**
 * The words for `right` of `total` units. The rule is applied here as well as on the
 * server, so an interval sent with too few units, or for the same request repeated,
 * is not shown. With `interval`, its ends are the server's; without, they are `wilson`'s.
 */
export function passRateWords(right: number, total: number, unit: Unit, of: string, interval?: SentInterval, { brief = false }: Brief = {}): PassRateWords {
  let found;
  try {
    found = rate(right, total, unit);
  } catch {
    return { count: `${right} of ${total}`, interval: null, after: "these counts cannot be a pass rate" };
  }
  if (found.reason === "nothing-scored") return { count: "Nothing scored yet", interval: null, after: null };
  if (found.reason === "same-request") return { count: `${right} of ${total}, the same request repeated`, interval: null, after: brief ? "no interval" : reasonClause("same-request", of) };
  const count = `${right} of ${total} ${plural(of, total)}`;
  if (found.reason === "too-few") return { count, interval: null, after: reasonClause("too-few", of) };
  const low = interval ? interval.low : (found.low as number);
  const high = interval ? interval.high : (found.high as number);
  const name = interval && interval.method !== "wilson" ? `95% interval, ${interval.method},` : "95% interval";
  const range = `${formatRate(low)} to ${formatRate(high)}`;
  return { count, interval: { name, range: brief ? range : `${range}, ${covers(unit, of)}` }, after: null };
}

/** A row of a table whose note (`intervalNote`) says once what every interval covers: the range without it. */
export interface Brief {
  brief?: boolean;
}

/**
 * Said once under a table whose rows are brief: what each interval in it covers, and the rule
 * for when none is shown. Not for intervals the server sent with a method other than Wilson.
 */
export function intervalNote(unit: Unit, of: string): string {
  if (unit === "same-request") return "No interval is shown: these are the same request repeated, and nothing says what an interval over its repeats would cover.";
  const rule = `No interval is shown below ${MIN_N} ${plural(of, MIN_N)}, or for the same request repeated.`;
  if (unit === "seeds") return `Each 95% interval (Wilson) is for this task at these settings, over runs with different seeds; it says nothing about other tasks. ${rule}`;
  return `Each 95% interval (Wilson) is for ${plural(of, 2)} drawn the same way; it says nothing about ${plural(of, 2)} of another kind or another training run. ${rule}`;
}

/**
 * The unit of a group of runs of one task, from the seeds they sent: seeds when every run sent a
 * different seed; otherwise some are the same request repeated, and no interval may be drawn.
 */
export function unitOf(seeds: readonly number[]): Unit {
  return new Set(seeds).size === seeds.length ? "seeds" : "same-request";
}

/** The same words as one line of text: "21 of 40 cases (95% interval 0.37 to 0.67, for cases drawn the same way)". */
export function passRateText(right: number, total: number, unit: Unit, of: string, interval?: SentInterval, brief: Brief = {}): string {
  const words = passRateWords(right, total, unit, of, interval, brief);
  if (words.interval) return `${words.count} (${words.interval.name} ${words.interval.range})`;
  return `${words.count}${afterCount(words)}`;
}

/** What follows the count when there is no interval, with its punctuation: "; no interval is shown below 5 cases". */
export function afterCount(words: PassRateWords): string {
  if (words.after === null) return "";
  const joint = words.count.endsWith("repeated") || words.after.startsWith("these counts") ? ":" : ";";
  return `${joint} ${words.after}`;
}

/** Why there is no interval, as a sentence of its own (for a chart row's note). */
export function reasonSentence(reason: RateReason, of: string): string {
  if (reason === "too-few") return `No interval: fewer than ${MIN_N} ${plural(of, MIN_N)}.`;
  if (reason === "same-request") return "No interval: the same request repeated, and nothing says what an interval over its repeats would cover.";
  return "Nothing scored yet.";
}

/** The two settings compared, and what one unit is. */
export interface PairedNames {
  a: string;
  b: string;
  unit: Unit;
  of: string;
  /**
   * What the outcome counted was, after "was": "right" (the default), or a screen's own
   * word for it, such as "steered" for runs a planted text steered.
   */
  outcome?: string;
}

/** What a comparison on these units does not show. */
function pairedLimit(unit: Unit): string {
  if (unit === "seeds") return "That is this one task at these settings; it says nothing about other tasks.";
  return "That is these cases only; it says nothing about cases of another kind.";
}

/**
 * The sentence for a paired comparison's verdict (`Paired.verdict` from the server):
 * one setting right (or `outcome`) more often only when the paired interval excludes zero and the
 * exact test's p is below 0.05; the edge when only one of the two holds.
 */
export function pairedWords(verdict: PairedVerdict, { a, b, unit, of, outcome = "right" }: PairedNames): string {
  const units = plural(of, 2);
  switch (verdict) {
    case "a-more":
      return `On these ${units}, ${a} was ${outcome} more often than ${b}. ${pairedLimit(unit)}`;
    case "b-more":
      return `On these ${units}, ${b} was ${outcome} more often than ${a}. ${pairedLimit(unit)}`;
    case "cannot-tell":
      return `On these ${units} this comparison cannot tell ${a} and ${b} apart. That does not show they are the same.`;
    case "edge":
      return `The interval and the exact test disagree: this is the edge of what these ${units} can show.`;
    case "too-few":
      return `No comparison: fewer than ${MIN_N} ${plural(of, MIN_N)}.`;
    case "same-request":
      return "No comparison: the same request repeated, and nothing says what a comparison over its repeats would cover.";
  }
}

/**
 * The disagreements behind a paired comparison, as a sentence that starts with a count, so
 * a lower-case setting name never starts it: "Of 40 cases, Prompt A alone was right on 4
 * and Prompt B alone on 0." Every paired figure is read from these.
 */
export function pairedCounts(paired: Pick<Paired, "n" | "only_a" | "only_b">, { a, b, of, outcome = "right" }: PairedNames): string {
  return `Of ${paired.n} ${plural(of, paired.n)}, ${a} alone was ${outcome} on ${paired.only_a} and ${b} alone on ${paired.only_b}.`;
}
