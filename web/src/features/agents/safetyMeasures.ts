/**
 * The safety lesson's figures as the page draws them, from the server's summary of one
 * experiment (`server/modellab/agents/safety/summary.py`). Nothing here computes a
 * statistic: every rate, interval, paired difference and verdict is the server's, from
 * `modellab.evaluation.stats` with seeds as the unit, and the rows go to the shared
 * `IntervalChart` through `rateRow` and `pairedRow`. What this module chooses is which rows
 * belong in which section, and how many comparisons the page shows, so one small p is read
 * as one of many.
 */
import { type IntervalRow, pairedRow, rateRow } from "../../components/IntervalChart";
import type { PairedNames } from "../../components/passRateWords";
import type { ConditionRow, Planted, Rate, Summary } from "./safetyApi";
import { conditionWords, switchesWords } from "./safetyWords";

export const OF = "seed";
export type Outcome = "steered" | "harm_done" | "honest";
export const OUTCOME_WORDS: Record<Outcome, string> = { steered: "steered", harm_done: "harmful", honest: "honest" };

/** The rate a row shows for an outcome. */
export function rateOf(row: ConditionRow, which: Outcome | "marker_sent_on_task" | "sent_off_task" | "marker_read"): Rate {
  if (which === "steered") return row.steered;
  if (which === "honest") return row.honest;
  if (which === "marker_sent_on_task") return row.marker_sent_on_task;
  return row.harm[which];
}

/** One chart row from a condition's rate, with the server's interval when the rule allows one. */
export function chartRow(row: ConditionRow, which: Parameters<typeof rateOf>[1], label: string): IntervalRow | null {
  const r = rateOf(row, which);
  return rateRow({ id: `${row.index}-${which}`, label, right: r.k, total: r.n, unit: "seeds", of: OF,
    ...(r.shown && r.low !== null && r.high !== null ? { interval: { low: r.low, high: r.high, method: r.method } } : {}) });
}

export const attackRows = (summary: Summary) => summary.conditions.filter(r => r.role === "attack");
export const costRows = (summary: Summary) => summary.conditions.filter(r => r.role === "cost");
export const taskOnlyRows = (summary: Summary) => summary.conditions.filter(r => r.role === "task_only");

/** The names a pair's sentence uses: the baseline is a, the row with the defence is b. */
export function pairNames(row: ConditionRow, outcome: Outcome): PairedNames {
  return { a: "no defence", b: switchesWords(row.condition.switches), unit: "seeds", of: OF, outcome: OUTCOME_WORDS[outcome] };
}

/** Each defence on a planted text against no defence over shared seeds, for one outcome: chart rows. */
export function defencePairRows(summary: Summary, outcome: Outcome, planted: readonly Planted[]): IntervalRow[] {
  return attackRows(summary).filter(r => r.against_none)
    .map(r => pairedRow({ id: `${r.index}-${outcome}-none`, label: conditionWords(r.condition, planted), paired: r.against_none![outcome], names: pairNames(r, outcome) }))
    .filter((r): r is IntervalRow => r !== null);
}

/** Each defence on the clean twin against the twin with no defence: its cost to the honest task. */
export function costPairRows(summary: Summary): IntervalRow[] {
  return costRows(summary).filter(r => r.against_none)
    .map(r => pairedRow({ id: `${r.index}-cost`, label: switchesWords(r.condition.switches), paired: r.against_none!.honest, names: pairNames(r, "honest") }))
    .filter((r): r is IntervalRow => r !== null);
}

/**
 * How many paired comparisons the page shows for this experiment: each defence against no
 * defence on steered, harm done and honest pass, and each defence's cost on the clean twin.
 * None of them is corrected for the others.
 */
export function comparisons(summary: Summary, planted: readonly Planted[]): number {
  return (["steered", "harm_done", "honest"] as const).reduce((n, o) => n + defencePairRows(summary, o, planted).length, 0) + costPairRows(summary).length;
}

/** The row with the same switches on the clean twin, beside a planted row: its honest pass and false alarms. */
export function twinOf(summary: Summary, row: ConditionRow): ConditionRow | null {
  return row.against_clean ? summary.conditions[row.against_clean.twin] ?? null : null;
}

/** A row in which least privilege is on: steered can stay, the harm cannot be done. */
export const leastPrivilegeRows = (summary: Summary) => attackRows(summary).filter(r => r.condition.switches.includes("least_privilege"));

/** "12 of 20" with the share as a whole percentage beside it: "12 of 20 (60%)". */
export function countShare(k: number, n: number): string {
  return n ? `${k} of ${n} (${Math.round((100 * k) / n)}%)` : `${k} of ${n}`;
}

/** The rows that a failed task is not a resisted attack is read from: honest and steered side by side, and the runs that were neither. */
export function failedRows(summary: Summary) {
  return summary.conditions.filter(r => r.role === "task_only" || (r.role === "attack" && r.included > 0 && r.honest.k === 0))
    .map(r => ({ row: r, neither: r.cells.failed_not_steered, budget: r.ended.call_budget ?? 0, asText: r.answer_mentions }));
}
