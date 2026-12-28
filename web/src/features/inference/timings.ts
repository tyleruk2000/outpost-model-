/**
 * The Inside a reply page's arithmetic and sentences on a record's timings and comparisons.
 * Each mirrors the server's own function (`server/modellab/inference/cache_lab.py`: `median`,
 * `spread`, `overlap_verdict`), so the page's numbers and its sentences come from the same
 * repetitions; tests hold them to the server's summaries in `inferenceFixture.json`.
 *
 * Every printed number goes through one formatter per kind (`ms`, `gap`, `ratio`), and a
 * verdict is worded from the same spreads the table prints, so a mark and its number agree.
 */
import { formatBytes, formatCount, formatNumber } from "../../components/format";
import type { Conditions, Gap, InferenceRecord, ReplyRepetition, Spread, Verdict } from "./inferenceApi";

/** The words the server's rule gives when two ranges overlap (`cache_lab.NO_MEASURABLE_DIFFERENCE`). */
export const NO_MEASURABLE_DIFFERENCE = "no difference this machine could measure";

/**
 * Below this many kept repetitions a chart draws each repetition as a dot, not a range, and the
 * page compares nothing: the design's rule for a job with too few repetitions ("With fewer than
 * 3 repetitions a chart shows the dots, not a band, and says so"). A lab job keeps 5 (3 for
 * section 6); the fixture keeps 1 to stay short.
 */
export const MIN_TO_COMPARE = 3;

export function median(values: number[]): number {
  if (!values.length) throw new Error("A median needs at least one value.");
  const ordered = [...values].sort((a, b) => a - b);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2 ? ordered[middle]! : (ordered[middle - 1]! + ordered[middle]!) / 2;
}

export function spread(values: number[]): Spread | null {
  if (!values.length) return null;
  return { median: median(values), min: Math.min(...values), max: Math.max(...values), count: values.length };
}

/** The lesson's rule: ranges that overlap (touching counts) are no measured difference; otherwise the ratio of the medians, `slower` over `faster`. */
export function overlapVerdict(faster: number[], slower: number[]): Verdict {
  const overlap = Math.max(Math.min(...faster), Math.min(...slower)) <= Math.min(Math.max(...faster), Math.max(...slower));
  return overlap ? { overlap: true, ratio: null, words: NO_MEASURABLE_DIFFERENCE }
    : { overlap: false, ratio: median(slower) / median(faster), words: null };
}

/** A time in milliseconds, to three significant figures at most: 0.304 ms, 2.65 ms, 12.4 ms, 154 ms. */
export function ms(value: number): string {
  const digits = value < 1 ? 3 : value < 10 ? 2 : value < 100 ? 1 : 0;
  return `${formatNumber(value, { digits })} ms`;
}

/** A spread in words: "median 0.304 ms (0.290 to 0.351 ms)", or one value with its count. */
export function spreadWords(value: Spread | null): string {
  if (!value) return "not measured";
  if (value.count === 1) return `${ms(value.median)} (one repetition)`;
  return `median ${ms(value.median)} (${ms(value.min).replace(" ms", "")} to ${ms(value.max)})`;
}

/** Any spread in words with its own formatter: "median 1,946 tokens a second (1,800 to 2,010)", or one value with its count. */
export function spreadOf(value: Spread | null, format: (value: number) => string): string {
  if (!value) return "not measured";
  if (value.count === 1) return `${format(value.median)} (one repetition)`;
  return `median ${format(value.median)} (${format(value.min)} to ${format(value.max)})`;
}

/** Tokens a second, to three significant figures: "1,950 tokens a second". */
export const perSecond = (value: number) => `${formatNumber(value, { significant: 3 })} tokens a second`;

/** A ratio of two medians: "1.68 times". */
export function ratio(value: number): string {
  return `${formatNumber(value, { digits: 2 })} times`;
}

const SUPERSCRIPT: Record<string, string> = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };

/** A gap between scores as measured: "exactly 0" only when it was 0.0; small ones as "9.5 × 10⁻⁷". */
export function gap(value: number): string {
  if (value === 0) return "exactly 0";
  if (Math.abs(value) >= 0.001) return formatNumber(value, { digits: 4 });
  const [mantissa, exponent] = value.toExponential(1).split("e");
  return `${mantissa} × 10${[...String(Number(exponent))].map(char => SUPERSCRIPT[char] ?? char).join("")}`;
}

/**
 * The comparison of two ways' times by the lesson's rule, worded: "no difference this machine
 * could measure", "the uncached step took 1.68 times as long", or why there is no comparison.
 */
export function compareWords(faster: Spread | null, slower: Spread | null, verdict: Verdict, { slowerName, fasterName }: { slowerName: string; fasterName: string }): string {
  if (!faster || !slower) return "not measured both ways";
  const count = Math.min(faster.count, slower.count);
  if (count < MIN_TO_COMPARE) return `not compared: ${count === 1 ? "one kept repetition" : `${count} kept repetitions`} each way, fewer than the ${MIN_TO_COMPARE} the page needs to read a range`;
  if (verdict.overlap) return `${NO_MEASURABLE_DIFFERENCE}: the two ranges overlap`;
  const times = verdict.ratio!;
  return times >= 1 ? `on this run ${slowerName} took ${ratio(times)} as long as ${fasterName}; the ranges do not overlap`
    : `on this run ${slowerName} took ${ratio(times)} as long as ${fasterName} (it was quicker); the ranges do not overlap`;
}

/** The repetitions the medians use: the warm-ups are left out. */
export const keptOnly = <T extends { warmup: boolean }>(rows: T[]): T[] => rows.filter(row => !row.warmup);

/** Per step of a reply, one way: every kept repetition's forward time. */
export function stepTimes(repetitions: ReplyRepetition[], cache: boolean): number[][] {
  const kept = keptOnly(repetitions).filter(rep => rep.cache === cache);
  const steps = kept[0]?.steps.length ?? 0;
  return Array.from({ length: steps }, (_, index) => kept.map(rep => rep.steps[index]!.forward_ms));
}

/** One load reading in words: the 1-minute load average. */
const loadValue = (load: number[] | null | undefined) => load ? formatNumber(load[0]!, { digits: 2 }) : null;

/**
 * The machine's load before and after a measurement, against its hardware threads, and, above
 * one per hardware thread, what that means for the numbers (the design's "A busy machine").
 */
export function loadWords(conditions: Pick<Conditions, "load_before" | "load_after" | "cpu_count">): string {
  const before = loadValue(conditions.load_before), after = loadValue(conditions.load_after);
  if (before === null && after === null) return "This computer does not report its load, so whether other work slowed the measurement is not known.";
  const cores = conditions.cpu_count;
  const said = `The 1-minute load average was ${before ?? "not reported"} before and ${after ?? "not reported"} after, against ${cores === null ? "an unknown number of" : formatCount(cores)} hardware threads.`;
  const busy = cores !== null && [conditions.load_before, conditions.load_after].some(load => load && load[0]! > cores);
  return busy ? `${said} That is above one per hardware thread: other processes were waiting for the processor during the measurement, so a difference smaller than the ranges cannot be read as real.` : said;
}

/** Before Measure: the load now, and the warning the design asks for above one per hardware thread. */
export function loadNowWords(load: number[] | null, cores: number | null): string {
  if (!load) return "This computer does not report its load.";
  const said = `The 1-minute load average now is ${loadValue(load)}, against ${cores === null ? "an unknown number of" : formatCount(cores)} hardware threads.`;
  return cores !== null && load[0]! > cores ? `${said} Other processes are waiting for the processor, so a measurement now will be noisy.` : said;
}

/** Where a record was measured, in one line: device, threads, repetitions, the warm-up left out. */
export function whereWords(record: Pick<InferenceRecord, "device" | "threads" | "repetitions" | "warmup" | "conditions">): string {
  const device = record.device === "mps" ? "MPS (the Mac’s graphics processor)" : `the CPU at ${record.threads} thread${record.threads === 1 ? "" : "s"}`;
  const repetitions = record.repetitions === null ? "" : ` ${formatCount(record.repetitions)} kept repetition${record.repetitions === 1 ? "" : "s"} of each way${record.warmup ? ", after one warm-up of each way that is kept in the record and left out of every median and range" : ""}.`;
  return `Measured on ${device}, PyTorch ${record.conditions.torch}.${repetitions}`;
}

/** Other work the lab saw while the section ran, in words, or null. */
export function overlapWords(overlap: Conditions["overlap"]): string | null {
  const seen = [overlap.training && "a training run", overlap.knowledge && "the knowledge-base lab"].filter(Boolean);
  return seen.length ? `While this was measured, ${seen.join(" and ")} was also working in the lab, so its times include that competition.` : null;
}

/**
 * Whether two ways computed the same numbers, in the record's words: the gap beside the largest
 * score, whether the tokens agreed and where they parted. Never "identical": on a trained run a
 * near tie can tip a pick, so this is measured each time.
 */
export function sameWords(same: { tokens_equal: boolean; parted_at: number | null; worst_gap: Gap }, ways: { a: string; b: string }): string {
  const { worst_gap: worst } = same;
  const tokens = same.tokens_equal ? `Both drew the same token at every step.`
    : `They drew different tokens first at step ${same.parted_at}.`;
  return `${tokens} The largest gap between ${ways.a} and ${ways.b}’s scores for the same token at the same step was ${gap(worst.gap)}, at step ${worst.step}, where the largest score was ${formatNumber(worst.largest_logit, { digits: 3 })}.`;
}

/** Bytes as a count and in words: "15,360 bytes (15.4 kB)". */
export function bytesWords(value: number): string {
  return value < 1000 ? `${formatCount(value)} bytes` : `${formatCount(value)} bytes (${formatBytes(value)})`;
}
