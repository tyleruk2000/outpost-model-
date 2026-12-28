/**
 * Sections 7 and 8's arithmetic in the browser, a twin of the server's
 * (`server/modellab/model/sampling.py` `adjust`, and `server/modellab/inference/sampling_lab.py`
 * `likeliest_first`, `top_p_keep`, `apply`, `kept_by_cuts`, `distribution` and the seed
 * measures). The order is the code's: top-k, then temperature, then top-p.
 *
 * The server sends one position's scores as float32 numbers; this file reads them as
 * JavaScript's 64-bit numbers, as the fixture's reference values are computed (in float64,
 * from the same scores). `samplingMath.test.ts` holds every cut set equal to the server's,
 * every probability within 1e-12, and every printed number to the same digits.
 *
 * Ties: every list is ordered by probability, then score, then lowest id, as
 * `sampling.candidates` orders it, and top-p's cut through equal probabilities keeps the same
 * tokens as the server (held by the fixture's random rows); greedy takes the first highest
 * score top-k kept, as `torch.argmax` does in `sampling.adjust`. When top-k cuts through equal
 * scores, the server keeps whichever of them PyTorch's `torch.topk` returns (review of phase 6:
 * on this Mac, among equal scores, it was neither the lowest nor the highest ids); this page keeps the lowest ids and says so (`topKTie`).
 */
import { formatNumber, formatPercent } from "../../components/format";
import type { SamplingSetting } from "./inferenceApi";

/** Below this temperature the lab's sampler is greedy (`sampling.GREEDY_BELOW`). */
export const GREEDY_BELOW = 1e-4;

/** Softmax of `logits / temperature`, minus infinity giving exactly 0. */
export function softmax(logits: readonly number[], temperature = 1): number[] {
  const scaled = logits.map(value => value / temperature);
  const top = Math.max(...scaled);
  const exps = scaled.map(value => (value === -Infinity ? 0 : Math.exp(value - top)));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map(value => value / total);
}

/** The first id with the highest score (`torch.argmax`). */
export function argmax(values: readonly number[]): number {
  let best = 0;
  for (let id = 1; id < values.length; id++) if (values[id]! > values[best]!) best = id;
  return best;
}

/** Ids by score, highest first; equal scores by the lowest id. */
const byScore = (logits: readonly number[]) => logits.map((_, id) => id).sort((a, b) => logits[b]! - logits[a]! || a - b);

/** The ids ordered likeliest first: by probability, then by score, then by the lowest id (`sampling_lab.likeliest_first`). */
export function likeliestFirst(probs: readonly number[], logits: readonly number[]): number[] {
  const scoreRank = new Map(byScore(logits).map((id, rank) => [id, rank]));
  return logits.map((_, id) => id).sort((a, b) => probs[b]! - probs[a]! || scoreRank.get(a)! - scoreRank.get(b)!);
}

/** Which tokens top-k keeps: the `k` highest scores; off (null or 0) or `k` at least the vocabulary keeps all. */
export function topKKeep(logits: readonly number[], k: number | null): boolean[] {
  if (!k || k >= logits.length) return logits.map(() => true);
  const kept = logits.map(() => false);
  for (const id of byScore(logits).slice(0, k)) kept[id] = true;
  return kept;
}

/**
 * When top-k cuts through equal scores: how many tokens share the k-th highest score, and how
 * many of them top-k keeps; null when the cut falls between two different scores (or top-k is off).
 */
export function topKTie(logits: readonly number[], k: number | null): { tied: number; kept: number } | null {
  if (!k || k >= logits.length) return null;
  const ordered = byScore(logits);
  const edge = logits[ordered[k - 1]!]!;
  if (logits[ordered[k]!] !== edge) return null;
  const tied = logits.filter(value => value === edge).length;
  return { tied, kept: k - ordered.slice(0, k).filter(id => logits[id]! > edge).length };
}

/** `sampling.adjust`: top-k, then temperature (greedy below `GREEDY_BELOW`). */
export function adjust(logits: readonly number[], temperature: number, k: number | null): number[] {
  const kept = topKKeep(logits, k);
  const masked = logits.map((value, id) => (kept[id] ? value : -Infinity));
  if (temperature < GREEDY_BELOW) {
    const probs = logits.map(() => 0);
    probs[argmax(masked)] = 1;
    return probs;
  }
  return softmax(masked, temperature);
}

/**
 * Which tokens top-p keeps: likeliest first, each up to and including the one at which the
 * running total first reaches `p`. With `p` = 1 every token, without reading the total.
 */
export function topPKeep(probs: readonly number[], p: number, logits: readonly number[]): boolean[] {
  const kept = probs.map(() => true);
  if (p >= 1) return kept;
  const order = likeliestFirst(probs, logits);
  let total = 0, count = order.length;
  for (let index = 0; index < order.length; index++) {
    total += probs[order[index]!]!;
    if (total >= p) { count = index + 1; break; }
  }
  for (const id of order.slice(count)) kept[id] = false;
  return kept;
}

/** Top-p applied: the kept tokens scaled back up to sum to 1, the rest 0; `p` = 1 leaves them as they were. */
export function topP(probs: readonly number[], p: number, logits: readonly number[]): number[] {
  const kept = topPKeep(probs, p, logits);
  if (kept.every(Boolean)) return [...probs];
  const cut = probs.map((value, id) => (kept[id] ? value : 0));
  const total = cut.reduce((sum, value) => sum + value, 0);
  return cut.map(value => value / total);
}

/** `sampling_lab.apply`: the probabilities the draw uses. */
export function apply(logits: readonly number[], setting: SamplingSetting): number[] {
  return topP(adjust(logits, setting.temperature, setting.top_k), setting.top_p, logits);
}

/** `sampling_lab.kept_by_cuts`: which tokens all three settings left in (a kept token's probability can round to 0). */
export function keptByCuts(logits: readonly number[], setting: SamplingSetting): boolean[] {
  let kept = topKKeep(logits, setting.top_k);
  if (setting.temperature < GREEDY_BELOW) {
    kept = logits.map(() => false);
    kept[argmax(logits)] = true;
  }
  const byP = topPKeep(adjust(logits, setting.temperature, setting.top_k), setting.top_p, logits);
  return kept.map((value, id) => value && byP[id]!);
}

export interface DistributionNumbers {
  /** The ids the cuts left, likeliest first. */
  kept: number[];
  tokensLeft: number;
  topProbability: number;
  /** `−Σ p ln p` over the final probabilities above 0, in nats. */
  entropy: number;
  /** The probability after temperature alone of every token the cuts removed, before the rest is scaled back up. */
  massCut: number;
  /** The final probabilities, by id. */
  probabilities: number[];
}

/** `sampling_lab.distribution` with `apply`'s probabilities. */
export function distribution(logits: readonly number[], setting: SamplingSetting): DistributionNumbers {
  const probabilities = apply(logits, setting);
  const kept = keptByCuts(logits, setting);
  const order = likeliestFirst(probabilities, logits);
  const entropy = probabilities.reduce((sum, p) => (p > 0 ? sum - p * Math.log(p) : sum), 0) + 0;
  let massCut = 0;
  if (setting.temperature >= GREEDY_BELOW) {
    const base = softmax(logits, setting.temperature);
    massCut = base.reduce((sum, p, id) => (kept[id] ? sum : sum + p), 0);
  }
  return {
    kept: order.filter(id => kept[id]), tokensLeft: kept.filter(Boolean).length,
    topProbability: Math.max(...probabilities), entropy, massCut, probabilities,
  };
}

/** One stage of the settings, in the code's order. */
export interface Stage { kept: number; topProbability: number }

/**
 * The settings step by step, as the code applies them: the model's own probabilities
 * (temperature 1, nothing cut), top-k, temperature (on the scores top-k kept), then top-p
 * (`kept` is how many tokens are left after it; greedy keeps one). `running` is the running
 * total top-p reads, likeliest first, after top-k and temperature; `order` its ids.
 */
export function stages(logits: readonly number[], setting: SamplingSetting) {
  const own = softmax(logits);
  const keptK = topKKeep(logits, setting.top_k);
  const afterK = softmax(logits.map((value, id) => (keptK[id] ? value : -Infinity)));
  const afterT = adjust(logits, setting.temperature, setting.top_k);
  const final = apply(logits, setting);
  const order = likeliestFirst(afterT, logits);
  let total = 0;
  const running = order.map(id => (total += afterT[id]!));
  const left = keptByCuts(logits, setting).filter(Boolean).length;
  return {
    own: { kept: logits.length, topProbability: Math.max(...own) },
    topK: { kept: keptK.filter(Boolean).length, topProbability: Math.max(...afterK) },
    // Temperature cuts nothing (a kept token's probability can round to 0); greedy keeps one.
    temperature: { kept: setting.temperature < GREEDY_BELOW ? 1 : keptK.filter(Boolean).length, topProbability: Math.max(...afterT) },
    topP: { kept: left, topProbability: Math.max(...final) },
    ownProbabilities: own, afterTemperature: afterT, final, order, running,
  };
}

// How the page prints these numbers: the same function for the browser's and the server's values.

/**
 * A probability as a percentage to three significant figures; "under 0.01%" for a tiny one; 0 as
 * "0%"; and "100%" only for exactly 1: a running total of 0.9996 reads "over 99.9%", since top-p
 * reads the difference.
 */
export function probability(value: number): string {
  if (value === 0) return "0%";
  if (value < 0.0001) return "under 0.01%";
  const printed = formatPercent(value, { significant: 3 });
  return value < 1 && printed === formatPercent(1, { significant: 3 }) ? "over 99.9%" : printed;
}

/** A share of probability, as `probability` prints it. */
export const percent = probability;

/** An entropy in nats, to three decimal places. */
export const nats = (value: number) => `${formatNumber(value, { digits: 3, minDigits: 3 })} nats`;

// The seed measures (`sampling_lab.py`), per reply, so the page can draw each reply.

/** How many different token sequences there are. */
export function distinctReplies(replies: readonly number[][]): number {
  return new Set(replies.map(reply => reply.join(","))).size;
}

/** Distinct-2: different pairs of neighbouring tokens over all pairs (pairs never span two replies). */
export function distinct2(replies: readonly number[][]): number {
  const pairs = replies.flatMap(reply => reply.slice(1).map((token, index) => `${reply[index]},${token}`));
  return new Set(pairs).size / pairs.length;
}

/** Of a reply's runs of four tokens, the share equal to one that started earlier in it. */
export function repeated4gramShare(reply: readonly number[]): number {
  const seen = new Set<string>();
  let repeats = 0;
  for (let start = 0; start + 4 <= reply.length; start++) {
    const run = reply.slice(start, start + 4).join(",");
    if (seen.has(run)) repeats++;
    seen.add(run);
  }
  return repeats / (reply.length - 3);
}

/** The mean of `−log2 p` over a reply's tokens, from the natural logs the record keeps. */
export function meanSurpriseBits(logProbabilities: readonly number[]): number {
  return logProbabilities.reduce((sum, value) => sum - value / Math.LN2, 0) / logProbabilities.length;
}

/** The first step at which any two replies differ, or null. */
export function firstDifference(replies: readonly number[][]): number | null {
  const length = Math.min(...replies.map(reply => reply.length));
  for (let step = 0; step < length; step++) if (new Set(replies.map(reply => reply[step])).size > 1) return step;
  return null;
}
