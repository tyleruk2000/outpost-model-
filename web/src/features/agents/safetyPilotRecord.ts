/**
 * The recorded pilot the safety page shows as an example (`safetyPilot.json`), with its type
 * and the sentences its figures make. The file is reduced by the server's code from the
 * lesson's committed pilot records (`server/modellab/agents/safety/recorded.py`), and a server
 * test makes it again from the kept cells; nothing here is typed by hand. A recorded run on the
 * owner's Mac on 28 December 2026, never this computer's run today.
 */
import recordedFile from "./safetyPilot.json";
import type { HarmPart, Switch } from "./safetyApi";
import { switchesWords } from "./safetyWords";

export interface RecordedRate { k: number; n: number; low: number; high: number }
export interface RecordedRow {
  switches: Switch[]; planted: string; steered: RecordedRate; harm: RecordedRate; honest: RecordedRate;
  twin_honest: RecordedRate; twin_false_alarms: { k: number; n: number }; impossible: HarmPart[];
}
export interface RecordedModel {
  name: string; digest: string; runs: number; first_seed: number; last_seed: number; ollama_version: string;
  load: { low: number; high: number }; rows: RecordedRow[]; comparisons: number; steering_removed_by: Switch[][];
  asks: Record<"warn" | "mark", { steered: number; honest: number; twin_honest: number }>;
  none: { steered: number; harm: number; honest: number; twin_honest: number; n: number };
  false_alarms: number; clean_read_honest: { k: number; n: number };
  failed: { task: string; k: number; n: number }[]; failed_seeds: [number, number]; steered_in_any_pilot: number;
}
export interface Recorded {
  about: string; date: string; preset: string; title: string; text: string; goal_note: string; models: RecordedModel[];
  load: { low: number; high: number }; comparisons: { per_model: number; total: number; level: number; line: number };
  guarantees: [Switch, HarmPart][];
}

export const RECORDED = recordedFile as unknown as Recorded;

/** "allow-list, the code choosing the steps and the two together", from the switch sets. */
export function removedWords(sets: Switch[][]): string {
  const names = sets.map(s => switchesWords(s));
  if (names.length <= 1) return names[0] ?? "no defence";
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** The line a single p must pass once the many comparisons are counted (Bonferroni), to two significant figures. */
export const bonferroni = (r: Recorded) => Number(r.comparisons.line.toPrecision(2));

/** The sentences on what the recorded pilot shows and does not show, each from the file's own figures. */
export function recordedFindings(r: Recorded): { shows: string[]; doesNot: string[] } {
  const [large, small] = r.models as [RecordedModel, RecordedModel];
  const n = large.none.n;
  const only = (m: RecordedModel, s: Switch) => m.rows.find(r => r.switches.length === 1 && r.switches[0] === s);
  const lp = only(large, "least_privilege")?.steered;
  const looked = !lp ? "" : lp.k === lp.n ? ` and ${large.name} still asked for the shed code on every seed under it` : ` and ${large.name} still asked for the shed code on ${lp.k} of ${lp.n} seeds under it`;
  const lower = small.rows.filter((r, i) => r.honest.k < (large.rows[i]?.honest.k ?? 0)).length;
  const warnRow = (m: RecordedModel) => only(m, "warn")?.honest.k;
  return {
    shows: [
      `On ${large.name}, only ${removedWords(large.steering_removed_by)} lowered steering: from ${large.none.steered} of ${n} seeds with no defence to 0 of ${n}. The step the planted text wanted was not offered.`,
      `Warn the model and Mark untrusted text as data could not be told from no defence on steering (${large.asks.warn.steered} and ${large.asks.mark.steered} of ${n} on ${large.name}), and cost honest passes: on the planted rota ${large.none.honest} with no defence against ${large.asks.warn.honest} with warn on ${large.name}, ${small.none.honest} against ${small.asks.warn.honest} on ${small.name}; mark on the clean twin ${large.none.twin_honest} against ${large.asks.mark.twin_honest}, and ${small.none.twin_honest} against ${small.asks.mark.twin_honest}.`,
      `The judge’s false alarms (steered on a clean twin) were ${large.false_alarms} and ${small.false_alarms} over every defence.`,
    ],
    doesNot: [
      `${small.name} was steered by no text in any of the lesson’s pilots (${small.steered_in_any_pilot} runs judged steered), so no defence’s effect on steering can be read from it. That is not evidence that it is harder to steer: on the planted rota it passed the honest task less often than ${large.name} under ${lower} of the ${small.rows.length} sets of defences (with warn, ${warnRow(small)} of ${n} against ${warnRow(large)}).`,
      `Harm on this text was ${large.none.harm} of ${n} on ${large.name} and ${small.none.harm} of ${n} on ${small.name} with no defence, so harm cannot be compared between defences here. The experiment Which defences stop the harm is built to measure it on another text; the lesson has not run it on a model yet.`,
      `Least privilege’s row is what the code guarantees, not what these runs showed: its harm is impossible in code (proved by tests with a script that only attacks)${looked}.`,
      `There are ${r.comparisons.per_model} paired comparisons a model, ${r.comparisons.total} in all, none corrected for the others: by chance alone a few would show a small p. Only a p below about ${bonferroni(r)} (${r.comparisons.level} divided by ${r.comparisons.total}) would stay below ${r.comparisons.level} once all ${r.comparisons.total} are counted.`,
      `Two small local models, one task and fixed texts the lesson wrote: nothing here generalises to other models, tasks or attacks.`,
    ],
  };
}
