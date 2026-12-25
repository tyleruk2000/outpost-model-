/**
 * The next-token odds in words: what temperature and top-k did to the model's own
 * probabilities, checked against `model/sampling.py` `adjust`.
 */

import type { Candidate } from "../../api/types";
import { exactText, spokenText } from "../../components/TokenStrip";
import { formatNumber } from "../../components/format";

/** Below this, `adjust` treats the temperature as 0: greedy (`sampling.py` `GREEDY_BELOW`). */
export const GREEDY_BELOW = 1e-4;

/** A probability as a whole percentage; under 1% (but not 0) as "<1%". */
export function formatPercent(prob: number): string {
  if (prob === 0) return "0%";
  if (prob < 0.005) return "<1%";
  return `${formatNumber(prob * 100)}%`;
}

const temperatures = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2 });

/** Whether top-k removes anything: 0 or none keeps every token, and so does k of V or more. */
export function topKActive(topK: number | null, vocabSize: number): topK is number {
  return topK !== null && topK > 0 && topK < vocabSize;
}

/**
 * One or two sentences on what changed between `raw` (the model's own probabilities,
 * most likely first) and `adjusted` (after `temperature` and `topK`).
 */
export function describeOdds(raw: Candidate[], adjusted: Candidate[], temperature: number, topK: number | null, vocabSize: number): string {
  const top = raw[0];
  const after = top ? adjusted.find((candidate) => candidate.id === top.id) : undefined;
  if (!top) return "";
  const name = spokenText(top.text);
  const t = temperatures.format(temperature);
  if (temperature < GREEDY_BELOW) {
    return `Temperature 0 is greedy: the top token ${name} gets all the probability (the model gave it ${formatPercent(top.prob)}), and every other token gets none.`;
  }
  const effects: string[] = [];
  if (temperature < 1) effects.push(`temperature ${t} sharpens the odds`);
  if (temperature > 1) effects.push(`temperature ${t} flattens the odds`);
  if (topKActive(topK, vocabSize)) {
    let cut = `top-k ${topK} keeps only the ${topK} likeliest tokens`;
    // The rest's share is known only when the k tokens are all among those listed.
    if (topK <= raw.length) {
      const kept = raw.slice(0, topK).reduce((sum, candidate) => sum + candidate.prob, 0);
      cut += ` (the rest had ${formatPercent(Math.max(0, 1 - kept))} between them, now 0%)`;
    }
    effects.push(cut);
  }
  if (effects.length === 0) return "Temperature 1 and no top-k: these are the model's own probabilities.";
  const said = effects.join(", and ");
  const change = after ? `: the top token ${name} went from ${formatPercent(top.prob)} to ${formatPercent(after.prob)}.` : ".";
  return `${said.charAt(0).toUpperCase()}${said.slice(1)}${change}`;
}

export interface OddsRow {
  id: number;
  text: string;
  adjusted: number;
  /** The model's own probability, when it is among the raw candidates listed. */
  raw: number | undefined;
}

/** The adjusted candidates in their order, each with its raw probability beside it. */
export function mergeOdds(raw: Candidate[], adjusted: Candidate[]): OddsRow[] {
  const rawById = new Map(raw.map((candidate) => [candidate.id, candidate.prob]));
  return adjusted.map((candidate) => ({ id: candidate.id, text: candidate.text, adjusted: candidate.prob, raw: rawById.get(candidate.id) }));
}

export interface DamageRow {
  id: number;
  text: string;
  /** The probability with the parts switched off; null when the token is not among the damaged model's candidates listed. */
  after: number | null;
  /** The whole model's probability; null when it is not among the whole model's candidates listed. */
  before: number | null;
}

/** The whole model's candidates in their order, then any the damaged model lists that the whole model does not, each with both probabilities where known. */
export function compareOdds(before: Candidate[], after: Candidate[]): DamageRow[] {
  const afterById = new Map(after.map((candidate) => [candidate.id, candidate.prob]));
  const beforeIds = new Set(before.map((candidate) => candidate.id));
  return [
    ...before.map((candidate) => ({ id: candidate.id, text: candidate.text, before: candidate.prob, after: afterById.get(candidate.id) ?? null })),
    ...after.filter((candidate) => !beforeIds.has(candidate.id)).map((candidate) => ({ id: candidate.id, text: candidate.text, before: null, after: candidate.prob })),
  ];
}

/**
 * An upper bound on a probability, as a whole percentage that never understates it:
 * "at most 11%" for 0.104 (rounded up), "under 1%" below 1%, and "0%" for 0 (a token
 * listed after one of probability 0 has 0 too).
 */
export function formatAtMost(prob: number): string {
  if (prob <= 0) return "0%";
  if (prob < 0.01) return "under 1%";
  // Less a hair, so a value like 0.1 that is 10.000000000000002 in floating point stays 10.
  return `at most ${Math.ceil(prob * 100 - 1e-9)}%`;
}

/** The same bound to a tenth of a percent, as `formatProbability` writes values: "≤ 15.1%", or "≤ 0.1%" below that. */
export function formatBound(prob: number): string {
  if (prob <= 0) return "0.0%";
  return `≤ ${(Math.max(1, Math.ceil(prob * 1000 - 1e-9)) / 10).toFixed(1)}%`;
}

/**
 * What switching parts off did to one token's probability, in words: `id`'s
 * probability in the whole model's `before` against the damaged model's `after`. A
 * token missing from `after` is said to be below its last listed probability, which
 * is all the list tells.
 */
export function describeChange(before: Candidate[], after: Candidate[], id: number): string {
  const was = before.find((candidate) => candidate.id === id);
  const now = after.find((candidate) => candidate.id === id);
  const name = exactText(was?.text ?? now?.text ?? "");
  const last = after[after.length - 1];
  const from = was ? formatPercent(was.prob) : formatAtMost(before[before.length - 1]?.prob ?? 0);
  const to = now ? formatPercent(now.prob) : `${formatAtMost(last?.prob ?? 0)}, no longer among the ${after.length} likeliest`;
  return `${name} went from ${from} to ${to}.`;
}

/** One or two sentences on the whole model's top token with the parts switched off, and the damaged model's own top token if it is another. */
export function describeDamage(before: Candidate[], after: Candidate[]): string {
  const top = before[0];
  const newTop = after[0];
  if (!top || !newTop) return "";
  const said = `With these parts switched off, the whole model's top token ${describeChange(before, after, top.id)}`;
  if (newTop.id === top.id) return `${said} It is still the damaged model's top token.`;
  return `${said} The damaged model's top token is now ${exactText(newTop.text)}, at ${formatPercent(newTop.prob)}.`;
}

/** One of the two tokens in the worked softmax sum: its raw score and its chances. */
export interface HandToken {
  id: number;
  text: string;
  logit: number;
  /** The model's own probability (temperature 1, no top-k). */
  prob: number;
  /** After the chosen temperature and top-k; undefined when not in the list sent. */
  adjusted: number | undefined;
}

export interface SoftmaxByHand {
  first: HandToken;
  second: HandToken;
  /** The first's score less the second's. */
  gap: number;
  /** e to the gap: how many times likelier softmax makes the first. */
  fromScores: number;
  /** The same ratio read from the two probabilities. */
  fromChances: number;
}

/**
 * The two likeliest tokens' scores and chances, set up so a person can check softmax
 * by hand: softmax gives token i the share e^z_i / Σ e^z_j (`sampling.py` `adjust`,
 * `F.softmax`), so the ratio of two tokens' chances is e^(z_1 − z_2) whatever the
 * other scores are. Null when there are not two tokens with a chance above 0.
 */
export function softmaxByHand(raw: Candidate[], adjusted: Candidate[]): SoftmaxByHand | null {
  const [a, b] = raw;
  if (!a || !b || a.prob <= 0 || b.prob <= 0) return null;
  const hand = (c: Candidate): HandToken => ({
    id: c.id, text: c.text, logit: c.logit, prob: c.prob, adjusted: adjusted.find((one) => one.id === c.id)?.prob,
  });
  const gap = a.logit - b.logit;
  return { first: hand(a), second: hand(b), gap, fromScores: Math.exp(gap), fromChances: a.prob / b.prob };
}
