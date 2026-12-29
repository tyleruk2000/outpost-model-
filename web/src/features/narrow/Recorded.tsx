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
import { TableScroll } from "../../components/TableScroll";
import { loadWords, seconds } from "./parts";
import { Conclusions, type ReadResult, Rated, ResultView } from "./Result";

interface RecordedSeed { curve: CurvePoint[]; seconds: number; steps_done: number; threads: number; parameters: number; weight_bytes: number; weights_bytes?: number;
  load_before: Load; load_after: Load; peak_memory_bytes: number | null }
interface DevelopmentSeed { seed: number; dev_held: number; dev_free: number; dev_n: number; seconds: number; threads: number; load_1m: number | null; load_after_1m: number | null; peak_memory_bytes: number | null }
/** The dated amendment to the development cases after the one read (`server/modellab/narrow/amendment.json`). */
export interface Amendment {
  on: string;
  development_cases: { before: number; after: number; removed: string[]; inside: { "authored slips": number; "nonsense strings": number } };
  choice: { chosen: string; unchanged: boolean; median_after: Record<string, number>; at_most_after: Record<string, number> };
  pass_rule_development: { unchanged: boolean; rule: number; margins: Record<string, number[]> };
}

/** Lines of 28 December 2026 left out of one split by the fix of 29 December 2026 (lab-jr5): counts only. */
interface RemovedLines {
  lines: number; typed_words: number; authored_slips: { lines: number; words: number }; nonsense_words: { lines: number; words: number };
  other_query_words: { lines: number }; nothing_lines: { before: number; now: number };
  before: { n: number; sha256: string }; now: { n: number; sha256: string };
}
/**
 * The frozen setting trained again on the clean lines and counted on the development slips only
 * (`server/tests/fixtures/narrow/retrained.json`, reduced by `record.retrained_summary`): each arm's
 * count of the recorded run on the same slips beside the new run's. The authored test was not read.
 */
export interface Retrained {
  on: string; candidate: string; seeds: number[]; splits: string[];
  removed: Record<"new" | "known", RemovedLines>;
  arms: Record<string, { before: Rate; after: Rate }>;
  margins: Record<string, { before: number; after: number }>;
  trained: Record<string, { seconds: number; steps_done: number; threads: number; load_before: Load; load_after: Load }>;
  measured: { training_wall_seconds: number; load_start: Load; load_end: Load };
  threads: number;
}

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
  amendment: Amendment;
  timing: Timing;
  reads: number;
  measured: { training_wall_seconds: number; load_start: Load; load_end: Load; peak_memory_bytes_start: number | null; peak_memory_bytes_end: number | null };
  before: {
    topics: Record<string, Rate>; unseen: { test: { unseen: number; words: number }; held: { unseen: number; words: number }; how: string };
    sums: Record<string, { seed: number; right: number; checked: number }[]>; sums_steps: number; sums_recorded_at: string;
  };
  development: Record<string, DevelopmentSeed[]>;
  retrained: Retrained | null;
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
    : held.conclusion === "worse" ? `On the authored slips, the rule was right more often than the small GPT at each of its ${gpt.length} seeds: ${rule.k} of ${rule.n}, against ${range}.`
      : held.conclusion === "better" ? `On the authored slips, the small GPT was right more often than the rule at each of its ${gpt.length} seeds: ${range} of ${rule.n}, against ${rule.k}.`
        : `On the authored slips, the small GPT (right on ${range} of ${rule.n}) was not shown to differ from the rule (${rule.k}).`;
  const countedPart = !counted || countedK === undefined ? ""
    : counted.conclusion === "not shown" ? ` The counted corrector was right on ${countedK}; that could not be told apart from the rule, which does not mean the two do equally well.`
      : ` The counted corrector was right on ${countedK}, ${counted.conclusion} than the rule by the pass rule.`;
  return gptPart + countedPart;
}

/** What the recorded read covers and what it does not, from the record's own settings. */
export function coverWords(result: Pick<RecordedResult, "settings" | "seeds" | "frozen">): string {
  return `What this read covers: one word list (the built-in sample, “Being ready”), ${formatCount(result.frozen.ceiling.slips)} slips an AI agent wrote rather than slips people typed, and the lab’s Tiny GPT trained for ${formatCount(Number(result.settings.steps))} updates at ${result.seeds.length} seeds. It does not show how any arm would do on people’s own typing, on another library’s words, or with a larger model or longer training.`;
}

const longDate = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

/** The amendment of 29 December 2026 in one sentence, from its record: said once on the page. */
export function amendmentWords(amendment: Amendment): string {
  const { before, after, inside } = amendment.development_cases;
  const removed = before - after;
  const same = amendment.choice.unchanged && amendment.pass_rule_development.unchanged;
  const authoredSlips = inside["authored slips"];
  const nonsense = inside["nonsense strings"];
  const where = [authoredSlips ? `${authoredSlips} authored ${authoredSlips === 1 ? "slip" : "slips"}` : "", nonsense ? `a word of ${nonsense} nonsense ${nonsense === 1 ? "string" : "strings"}` : ""].filter(Boolean).join(" and ");
  return `On ${longDate.format(new Date(amendment.on))}, after the read, ${removed} development slips were found to be the same strings as words in queries the test scored (${where}) and were removed, leaving ${formatCount(after)}; ${same ? "no result changed direction" : "a result changed: see How the setting was chosen"}.`;
}

/** What the amendment changed for the choice of setting and the pass rule's development clause, from its record. */
export function amendmentDetail(result: Pick<RecordedResult, "amendment" | "dev" | "seeds">): string {
  const { amendment, dev } = result;
  const { before, after } = amendment.development_cases;
  const chosen = amendment.choice.chosen;
  const held = result.seeds.map(seed => dev.arms[`held-new-${seed}`]?.k).filter((k): k is number => k !== undefined);
  const counted = dev.arms["counted-new"]?.k;
  const rule = dev.arms.rule?.k;
  return `The medians above were counted on all ${formatCount(before)} and are kept as frozen. On the ${formatCount(after)} that remain, counted again from the offer each arm made on each slip with nothing trained again, ${chosen}’s median is ${amendment.choice.median_after[chosen]} and each other setting’s is at most its figure above, so ${amendment.choice.unchanged ? "the choice stands" : "the choice would differ"}. The rule was right on ${rule}, the counted corrector (new words) on ${counted} and the GPT held to the list (new words) on ${held.length > 1 ? `${held.slice(0, -1).join(", ")} and ${held.at(-1)}` : held.join("")}, so the pass rule’s development clause ${amendment.pass_rule_development.unchanged ? "gives the same answer" : "gives another answer"}.`;
}

const joined = (items: (string | number)[]) => items.length > 1 ? `${items.slice(0, -1).join(", ")} and ${items.at(-1)}` : items.join("");
const counted = (n: number, one: string, many: string) => `${formatCount(n)} ${n === 1 ? one : many}`;

/** The GPT held to the list on new words, each seed's development count before and after the retraining. */
function heldNew(retrained: Retrained, seeds: number[]) {
  const pairs = seeds.map(seed => retrained.arms[`held-new-${seed}`]).filter(pair => pair !== undefined);
  return { before: pairs.map(pair => pair.before.k), after: pairs.map(pair => pair.after.k) };
}

/**
 * The caveat on the one read (lab-jr5), said once, in the lead: which training lines held words of
 * the test's queries (counts from the record, never which), that it was found after the read, that
 * the read cannot be repeated, and what the development recount on clean lines showed. It never
 * says which way the lines moved the read: that was not measured.
 */
export function caveatWords(result: Pick<RecordedResult, "retrained" | "frozen" | "seeds">): string | null {
  const retrained = result.retrained;
  if (!retrained) return null;
  const { new: fresh, known } = retrained.removed;
  const nonsense = [
    fresh.nonsense_words.lines ? `${counted(fresh.nonsense_words.lines, "line", "lines")} of the new-words lines` : "",
    known.nonsense_words.lines ? `${counted(known.nonsense_words.lines, "line", "lines")} of the known-words lines` : "",
  ].filter(Boolean);
  const { before, after } = heldNew(retrained, result.seeds);
  const rule = retrained.arms.rule?.after;
  const behind = rule !== undefined && after.every(k => k < rule.k);
  const authored = fresh.authored_slips;
  return `Found after the read, on ${longDate.format(new Date(retrained.on))}: ${formatCount(authored.words)} of the ${formatCount(result.frozen.ceiling.slips)} authored slips were also typed words in the new-words training lines (${counted(authored.lines, "line", "lines")}, each answered with a training word, never the word the test expects)${nonsense.length ? `, and in ${joined(nonsense)} the typed word was a word of a nonsense string the test scores, answered with a word` : ""}. The rule uses no training lines. The read cannot be repeated, so its counts stand as recorded; which way those lines moved any count on the test was not measured. Trained again without them and counted on the ${formatCount(rule?.n ?? 0)} development slips, the GPT held to the list (new words) was right on ${joined(after)} (${joined(before)} before)${rule ? `, ${behind ? "still fewer than" : "against"} the rule’s ${rule.k}${behind ? " at every seed" : ""}` : ""}: see “Trained again on clean lines” below.`;
}

const RETRAINED_ARMS = ["rule", "counted-new", "counted-known", "held-new", "held-known", "free-new", "free-known"];

/** The arms of the retraining in the page's order: the rule, the counted correctors, then each GPT by seed. */
export function retrainedRows(retrained: Retrained): string[] {
  const names = Object.keys(retrained.arms);
  return RETRAINED_ARMS.flatMap(prefix => names.filter(name => name === prefix || name.startsWith(`${prefix}-`)).sort());
}

/** What the retraining shows on the development slips, and what it does not, from its record. */
export function retrainedWords(retrained: Retrained, seeds: number[]): { done: string; spread: string; clause: string; took: string } {
  const { new: fresh, known } = retrained.removed;
  const dropped = fresh.nothing_lines.before - fresh.nothing_lines.now + known.nothing_lines.before - known.nothing_lines.now;
  const { before } = heldNew(retrained, seeds);
  const same = Object.values(retrained.margins).every(margin => Math.sign(margin.before) === Math.sign(margin.after));
  const counts = ["counted-new", "counted-known"].every(arm => retrained.arms[arm] && retrained.arms[arm].before.k === retrained.arms[arm].after.k);
  return {
    done: `On ${longDate.format(new Date(retrained.on))}, after the read, the training lines whose typed word is a word of a query the test scores were taken out: ${counted(fresh.lines, "line", "lines")} of the new-words lines and ${counted(known.lines, "line", "lines")} of the known-words lines${dropped ? `, with ${counted(dropped, "line", "lines")} answered with nothing fewer, since there is one for each line with a letter dropped` : ""}. The frozen setting, ${retrained.candidate}, was then trained again on the owner’s Mac, on its processor, both splits, seeds ${joined(seeds)}, with the frozen settings: nothing was chosen again or tuned. The new models were scored on the development slips only.`,
    spread: `Each figure is one run per seed. Taking lines out changes which line each update draws, so each run differs from its first update on; how much of a change comes from the lines taken out and how much from the other draws was not measured. On these slips the recorded run’s three new-words seeds already differed by ${Math.max(...before) - Math.min(...before)}.`,
    clause: `The rule reads only the word list, so it is unchanged${counts ? "; the counted correctors, made again from the clean lines’ slips, were right on the same numbers as before" : ""}. ${same ? "Every arm stands on the same side of the rule as before, so the pass rule’s development clause gives the same answer at every seed." : "At least one arm moved to the other side of the rule: the pass rule’s development clause would answer differently."}`,
    took: `Training the six models took ${seconds(retrained.measured.training_wall_seconds)} on ${retrained.threads} threads, ${loadWords(retrained.measured.load_start)} at the start and ${loadWords(retrained.measured.load_end)} at the end.`,
  };
}

function RetrainedPart({ retrained, seeds }: { retrained: Retrained; seeds: number[] }) {
  const words = retrainedWords(retrained, seeds);
  const n = retrained.arms.rule?.after.n ?? 0;
  return <div className="nm-part">
    <h3>Trained again on clean lines</h3>
    <p>{words.done}</p>
    <TableScroll label="Development slips right, recorded run and trained again">
      <table className="data-table teaching-table">
        <caption>Development slips right of {formatCount(n)}: the recorded run and the run trained again on clean lines</caption>
        <thead><tr><th scope="col">Arm</th><th scope="col">Recorded run</th><th scope="col">Trained again</th><th scope="col">Change</th></tr></thead>
        <tbody>{retrainedRows(retrained).map(arm => {
          const pair = retrained.arms[arm]!;
          const change = pair.after.k - pair.before.k;
          return <tr key={arm}><th scope="row">{armName(arm)}</th><td className="nm-num">{formatCount(pair.before.k)}</td>
            <td className="nm-num">{formatCount(pair.after.k)}</td><td className="nm-num">{change > 0 ? `+${change}` : change === 0 ? "0" : `−${-change}`}</td></tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <p>{words.spread}</p>
    <p>{words.clause}</p>
    <p className="nm-caption">{words.took} The authored test was not read again.</p>
  </div>;
}

/**
 * Completion was not a blind read (review, 28 December 2026): before the settings were frozen, the
 * web fixture's stand-in read (commit 9b404dd4) scored both completion arms on the test words'
 * beginnings, and the builder saw the rule's count. Neither arm has a setting chosen on anything,
 * and rule.py, counted.py and scoring.py did not change before the read, which gave the same counts.
 */
export const COMPLETION_NOTE = "These completion counts were not a blind read: before the settings were frozen, a stand-in read made for this screen scored both completion arms on the test words’ beginnings, and the builder saw the rule’s count. Neither arm has a setting chosen on anything and their code did not change before the one read, which gave the same counts. Completion is not part of the pass rule.";

export function RecordedSection() {
  const result = RECORDED;
  const slips = result.frozen.ceiling.slips;
  const rule = result.scores.rule!;
  return <div className="nm-stack">
    <div className="nm-lead">
      <p className="nm-recorded-tag">Recorded on {formatDate(result.read_at)} on the owner’s Mac: the one read of the authored test. Not this computer’s run today.</p>
      <p><strong>{leadWords(result)}</strong></p>
      <Conclusions result={result} />
      <p>The rule was right on <Rated rate={rule.slips} of="slip" />.</p>
      <p>{coverWords(result)}</p>
      {caveatWords(result) && <p className="nm-caveat">{caveatWords(result)}</p>}
    </div>
    <p>
      Every arm was scored on the same {formatCount(slips)} authored slips: the rule; the counted corrector; and the lab’s Tiny GPT ({result.candidate}, seeds {result.seeds.join(", ")}), trained on the new-words lines and on the known-words lines, answering held to the list and free.
      The setting was chosen on the development cases alone and frozen, with the pass rule, before the test was read. The test was read {result.reads === 1 ? "once" : `${result.reads} times`}.
      {" "}{amendmentWords(result.amendment)}
    </p>
    <details className="nm-details">
      <summary>How the setting was chosen</summary>
      <p>{result.frozen.choosing_rule}</p>
      <ul>{Object.entries(result.frozen.development_medians).map(([name, median]) => <li key={name}>{name}: median {median} development cases right of {formatCount(result.amendment.development_cases.before)}, held to the list.</li>)}</ul>
      <p>{amendmentDetail(result)}</p>
      <p>{result.frozen.pass_rule}</p>
    </details>
    {result.retrained && <RetrainedPart retrained={result.retrained} seeds={result.seeds} />}
    <ResultView result={result} slipsN={slips} completionNote={COMPLETION_NOTE} />
    <div className="nm-part">
      <h3>What it took</h3>
      <p>Training the six models took {seconds(result.measured.training_wall_seconds)} on the lab’s clock, {result.conditions.threads} threads, {loadWords(result.measured.load_start)} at the start and {loadWords(result.measured.load_end)} at the end, with other work running.</p>
      <ul>{Object.entries(result.trained).map(([name, seed]) => <li key={name}>{armName(`held-${name}`).replace("GPT held to the list", "GPT")}: {formatCount(seed.steps_done)} updates in {seconds(seed.seconds)}.</li>)}</ul>
      <p className="nm-caption">The authored test was written by {result.authored.written_by} and checked by {result.authored.checked_by}, on {result.authored.written_on}.</p>
    </div>
  </div>;
}
