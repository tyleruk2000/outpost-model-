/**
 * Section 1: what was measured. The lesson's one read of the authored test, as recorded on the
 * owner's Mac (`narrowRecorded.json`, reduced by `server/modellab/narrow/record.py` `reduce` from
 * the committed record `server/tests/fixtures/narrow/final.json`, which
 * `server/tests/test_narrow_final_record.py` recomputes). It leads with the pass rule's two
 * conclusions, in the words fixed before the read, then shows every arm against the rule.
 *
 * It holds counts only: no test item and no arm's answer to one appears here.
 */
import { formatCount, formatDate } from "../../components/format";
import type { Rate } from "../../components/passRateStats";
import type { CurvePoint, Load, Timing } from "./narrowApi";
import recordedJson from "./narrowRecorded.json";
import { armName } from "./narrowWords";
import { loadWords, seconds } from "./parts";
import { Conclusions, type ReadResult, Rated, ResultView } from "./Result";

interface RecordedSeed { curve: CurvePoint[]; seconds: number; steps_done: number; threads: number; parameters: number; weight_bytes: number; weights_bytes?: number;
  load_before: Load; load_after: Load; peak_memory_bytes: number | null }
interface DevelopmentSeed { seed: number; dev_held: number; dev_free: number; dev_n: number; seconds: number; threads: number; load_1m: number | null; load_after_1m: number | null; peak_memory_bytes: number | null }

export interface RecordedResult extends ReadResult {
  read_at: string;
  candidate: string;
  frozen: { candidate: { name: string; steps: number }; development_medians: Record<string, number>; choosing_rule: string; pass_rule: string;
    ceiling: { slips: number; beyond_limit: number; another_as_near: number } };
  authored: { present: true; written_by: string; checked_by: string; written_on: string; parts: Record<string, number> };
  settings: Record<string, number | string>;
  seeds: number[];
  splits: string[];
  conditions: { threads: number; load_start: Load; load_end: Load | null; others: string[] };
  trained: Record<string, RecordedSeed>;
  dev: { arms: Record<string, Rate>; by_kind: Record<string, Record<string, { k: number; n: number }>> };
  timing: Timing;
  reads: number;
  measured: { training_wall_seconds: number; load_start: Load; load_end: Load; peak_memory_bytes_start: number | null; peak_memory_bytes_end: number | null };
  before: {
    topics: Record<string, Rate>; unseen: { test: { unseen: number; words: number }; held: { unseen: number; words: number }; how: string };
    sums: Record<string, { seed: number; right: number; checked: number }[]>; sums_steps: number; sums_recorded_at: string;
  };
  development: Record<string, DevelopmentSeed[]>;
}

export const RECORDED = recordedJson as unknown as RecordedResult;

/**
 * The read's result in one plain sentence, from the record: which way the GPT's conclusion went,
 * with the counts behind it, and what the counted corrector's comparison could say.
 */
export function leadWords(result: Pick<RecordedResult, "scores" | "verdicts">): string {
  const rule = result.scores.rule!.slips;
  const held = result.verdicts["held-new"];
  const counted = result.verdicts["counted-new"];
  const gpt = held ? held.arms.map(arm => result.scores[arm]!.slips.k) : [];
  const range = gpt.length ? `${Math.min(...gpt)} to ${Math.max(...gpt)}` : "";
  const countedK = result.scores["counted-new"]?.slips.k;
  const gptPart = !held ? "The GPT was not scored."
    : held.conclusion === "worse" ? `On slips written by hand, the rule was right more often than the small GPT at each of its ${gpt.length} seeds: ${rule.k} of ${rule.n}, against ${range}.`
      : held.conclusion === "better" ? `On slips written by hand, the small GPT was right more often than the rule at each of its ${gpt.length} seeds: ${range} of ${rule.n}, against ${rule.k}.`
        : `On slips written by hand, the small GPT (right on ${range} of ${rule.n}) was not shown to differ from the rule (${rule.k}).`;
  const countedPart = !counted || countedK === undefined ? ""
    : counted.conclusion === "not shown" ? ` The counted corrector was right on ${countedK}; that could not be told apart from the rule.`
      : ` The counted corrector was right on ${countedK}, ${counted.conclusion} than the rule by the pass rule.`;
  return gptPart + countedPart;
}

export function RecordedSection() {
  const result = RECORDED;
  const slips = result.frozen.ceiling.slips;
  const rule = result.scores.rule!;
  const dev = result.development[result.candidate] ?? [];
  return <div className="nm-stack">
    <div className="nm-lead">
      <p className="nm-recorded-tag">Recorded on {formatDate(result.read_at)} on the owner’s Mac: the one read of the authored test. Not this computer’s run today.</p>
      <p><strong>{leadWords(result)}</strong></p>
      <Conclusions result={result} />
      <p>The rule was right on <Rated rate={rule.slips} of="slip" />.</p>
    </div>
    <p>
      Every arm was scored on the same {formatCount(slips)} authored slips: the rule; the counted corrector; and the lab’s Tiny GPT ({result.candidate}, seeds {result.seeds.join(", ")}), trained on the new-words lines and on the known-words lines, answering held to the list and free.
      The setting was chosen on the development cases alone and frozen, with the pass rule, before the test was read. The test was read {result.reads === 1 ? "once" : `${result.reads} times`}.
    </p>
    <details className="nm-details">
      <summary>How the setting was chosen</summary>
      <p>{result.frozen.choosing_rule}</p>
      <ul>{Object.entries(result.frozen.development_medians).map(([name, median]) => <li key={name}>{name}: median {median} development cases right of {dev[0]?.dev_n ?? "the"}, held to the list.</li>)}</ul>
      <p>{result.frozen.pass_rule}</p>
    </details>
    <ResultView result={result} slipsN={slips} />
    <div className="nm-part">
      <h3>What it took</h3>
      <p>Training the six models took {seconds(result.measured.training_wall_seconds)} on the lab’s clock, {result.conditions.threads} threads, {loadWords(result.measured.load_start)} at the start and {loadWords(result.measured.load_end)} at the end, with other work running.</p>
      <ul>{Object.entries(result.trained).map(([name, seed]) => <li key={name}>{armName(`held-${name}`).replace("GPT held to the list", "GPT")}: {formatCount(seed.steps_done)} updates in {seconds(seed.seconds)}.</li>)}</ul>
      <p className="nm-caption">The authored test was written by {result.authored.written_by} and checked by {result.authored.checked_by}, on {result.authored.written_on}.</p>
    </div>
  </div>;
}
