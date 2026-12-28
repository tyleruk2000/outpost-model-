/**
 * The gateway tab's arithmetic, kept apart from what draws it so each rule can be tested
 * alone (gatewayMeasures.test.ts). Every input is a measured value from the gateway's log or
 * an experiment's record, or what the person typed; nothing here makes a figure up.
 *
 * - Spent: Ollama's own counts and `total_duration`, added up over every attempt that
 *   reached it. An attempt that timed out reports no counts (Ollama sends none for a request
 *   it did not finish), so it is counted as "not reported", never as zero tokens.
 * - Not spent by hits: estimated. Each hit is costed as the miss that kept its reply: the
 *   latest earlier line with the same cache key that went to a model as a miss and was
 *   answered by the model it asked. It assumes a repeat would have cost what the first did.
 * - Money: tokens times the person's price per million, only with both prices, the currency
 *   their price list gives and the date they read them (not after today). The lab ships no
 *   price.
 */
import type { LogLine } from "./gatewayApi";

type Attempt = LogLine["attempts"][number];

/** Attempts the lab ended before sending them: no model was asked. */
const NOT_SENT = new Set<Attempt["ended"]>(["injected", "refused_by_lab"]);

export interface Spent {
  requests: number;
  /** Attempts that reached Ollama. */
  attempts: number;
  /** Of those, how many reported their counts. */
  reported: number;
  notReported: number;
  promptTokens: number; outputTokens: number; modelNs: number;
}

const reportedCounts = (a: Attempt) => a.usage != null && (a.usage.prompt_eval_count != null || a.usage.eval_count != null);

export function spentOver(lines: readonly LogLine[]): Spent {
  const spent: Spent = { requests: lines.length, attempts: 0, reported: 0, notReported: 0, promptTokens: 0, outputTokens: 0, modelNs: 0 };
  for (const line of lines) {
    for (const a of line.attempts) {
      if (NOT_SENT.has(a.ended)) continue;
      spent.attempts += 1;
      if (reportedCounts(a)) spent.reported += 1; else spent.notReported += 1;
      spent.promptTokens += a.usage?.prompt_eval_count ?? 0;
      spent.outputTokens += a.usage?.eval_count ?? 0;
      spent.modelNs += a.timings_ns?.total_duration ?? 0;
    }
  }
  return spent;
}

/** Log ids (`g-<yyyymmdd>-<n>`) in the order the gateway gave them: by day, then by number (the number may pass 9999). */
export function byId(a: string, b: string): number {
  const parse = (id: string) => { const [, day = "", n = "0"] = id.split("-"); return [day, Number(n)] as const; };
  const [da, na] = parse(a), [db, nb] = parse(b);
  return da < db ? -1 : da > db ? 1 : na - nb;
}

export interface NotSpent { hits: number; matched: number; unmatched: number; promptTokens: number; outputTokens: number; modelNs: number }

/**
 * Estimated: what the hits among `lines` did not spend, each costed as its own first miss,
 * found in `all` (the whole log as read). A hit whose miss is no longer in the log, or whose
 * miss reported no counts, is left out and counted in `unmatched`.
 */
export function notSpentByHits(lines: readonly LogLine[], all: readonly LogLine[]): NotSpent {
  const out: NotSpent = { hits: 0, matched: 0, unmatched: 0, promptTokens: 0, outputTokens: 0, modelNs: 0 };
  const misses = all.filter(l => l.cache === "miss" && l.outcome === "answered" && l.key && l.attempts.length > 0);
  for (const hit of lines) {
    if (hit.outcome !== "cached" || !hit.key) continue;
    out.hits += 1;
    let found: LogLine | null = null;
    for (const m of misses) if (m.key === hit.key && byId(m.id, hit.id) < 0 && (!found || byId(m.id, found.id) > 0)) found = m;
    const a = found?.attempts.at(-1);
    if (!a || !reportedCounts(a)) { out.unmatched += 1; continue; }
    out.matched += 1;
    out.promptTokens += a.usage?.prompt_eval_count ?? 0;
    out.outputTokens += a.usage?.eval_count ?? 0;
    out.modelNs += a.timings_ns?.total_duration ?? 0;
  }
  return out;
}

/** The median, or null for fewer than 5 values (the design's rule: no average of fewer than 5; every value is shown beside it). */
export function medianShown(values: readonly number[]): number | null {
  if (values.length < 5) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/**
 * What the person typed: a price per million input and output tokens, the currency their
 * price list gives them in, and the date they read them. Kept in this tab only.
 */
export interface Price { input: string; output: string; currency: string; date: string }

export const MAX_CURRENCY = 24;
export const PRICE_MISSING = "Type both prices (numbers of zero or more), their currency and the date you read them to see this";

const priceOf = (text: string) => {
  if (!text.trim()) return null;
  const n = Number(text);
  return Number.isFinite(n) && n >= 0 ? n : null;
};

/** Today in this computer's own time zone, written as a date field writes it (yyyy-mm-dd). */
export function localToday(now = new Date()): string {
  const two = (n: number) => String(n).padStart(2, "0");
  return `${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}`;
}

const realDate = (text: string) => {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(text);
  if (!m) return false;
  const [year, month, day] = [Number(m[1]), Number(m[2]), Number(m[3])];
  const d = new Date(Date.UTC(year, month - 1, day));
  return d.getUTCFullYear() === year && d.getUTCMonth() === month - 1 && d.getUTCDate() === day;
};

/**
 * Why no money figure can be shown for this price, or null when one can. A date after
 * `today` is refused: nobody has read a price on a day still to come.
 */
export function priceProblem(price: Price, today: string): string | null {
  if (priceOf(price.input) == null || priceOf(price.output) == null || !price.currency.trim() || !price.date.trim()) return PRICE_MISSING;
  if (price.currency.trim().length > MAX_CURRENCY) return `Give the currency as the price list writes it, in at most ${MAX_CURRENCY} characters.`;
  if (!realDate(price.date)) return "Give the date you read the prices as a real date.";
  // Both are yyyy-mm-dd, so comparing the text compares the days.
  if (price.date > today) return `The date you read the prices is after today, ${today}: give the day you read them.`;
  return null;
}

export const priceReady = (price: Price, today: string) => priceProblem(price, today) == null;

/** Money, in the currency the person named: tokens times their price per million. Null unless `priceReady`. */
export function money(inputTokens: number, outputTokens: number, price: Price, today: string): number | null {
  if (!priceReady(price, today)) return null;
  return (inputTokens * priceOf(price.input)! + outputTokens * priceOf(price.output)!) / 1e6;
}

/** The parts of a body that go in the cache key besides the model's digest (gateway/request.py `canonical`); `stream` is not one. */
function keyed(body: unknown): Record<string, unknown> {
  const b = (body ?? {}) as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  for (const name of ["model", "messages", "options", "think"]) if (b[name] !== undefined) out[name] = b[name];
  return out;
}

/**
 * The fields in which two bodies differ in what goes in the cache key, such as
 * `messages[1].content`, as gateway/request.py `difference` names them. The digest is not in
 * a body: two bodies with no difference can still have different keys if the model's digest
 * changed between them, which the gateway's recorded keys show.
 */
export function differences(a: unknown, b: unknown): string[] {
  const found: string[] = [];
  const walk = (left: unknown, right: unknown, path: string) => {
    const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
    if (isObject(left) && isObject(right)) {
      for (const name of [...new Set([...Object.keys(left), ...Object.keys(right)])].sort()) {
        const inner = path ? `${path}.${name}` : name;
        if (!(name in left) || !(name in right)) found.push(inner); else walk(left[name], right[name], inner);
      }
    } else if (Array.isArray(left) && Array.isArray(right)) {
      for (let i = 0; i < Math.max(left.length, right.length); i++) {
        const inner = `${path}[${i}]`;
        if (i >= left.length || i >= right.length) found.push(inner); else walk(left[i], right[i], inner);
      }
    } else if (typeof left !== typeof right || left !== right) found.push(path);
  };
  walk(keyed(a), keyed(b), "");
  return found;
}

/**
 * Did Ollama compute calls sent together at the same time? Each call's working time lies
 * inside its own request, which lies inside the span, so working time added up longer than
 * the span means at least two overlapped (true). Within the span, the numbers do not show it
 * (false). Within a tenth above the span is too close to the lab's own timing to say (null),
 * as the Agents lab's workflows tab reads it.
 */
export function parallelReading(spanMs: number | null, workingMs: number | null): boolean | null {
  if (spanMs == null || workingMs == null) return null;
  return workingMs > spanMs * 1.1 ? true : workingMs <= spanMs ? false : null;
}

/** The bucket's level over a burst: at each request's release (`offset_ms`), its permits before and then after, in release order. Rows with no bucket are left out. */
export function bucketSteps(rows: readonly { offset_ms?: number | null; bucket: { before: number; after: number } | null }[]): { x: number; y: number }[] {
  return rows.filter(r => r.bucket && r.offset_ms != null)
    .sort((a, b) => a.offset_ms! - b.offset_ms!)
    .flatMap(r => [{ x: r.offset_ms!, y: r.bucket!.before }, { x: r.offset_ms!, y: r.bucket!.after }]);
}
