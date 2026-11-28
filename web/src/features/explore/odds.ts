/**
 * The next-token odds in words: what temperature and top-k did to the model's own
 * probabilities, checked against `model/sampling.py` `adjust`.
 */

import type { Candidate } from "../../api/types";
import { exactText } from "../../components/TokenStrip";

/** Below this, `adjust` treats the temperature as 0: greedy (`sampling.py` `GREEDY_BELOW`). */
export const GREEDY_BELOW = 1e-4;

/** A probability as a whole percentage; under 1% (but not 0) as "<1%". */
export function formatPercent(prob: number): string {
  if (prob === 0) return "0%";
  if (prob < 0.005) return "<1%";
  return `${Math.round(prob * 100)}%`;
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
  const name = exactText(top.text);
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
