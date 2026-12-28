/**
 * Section 1: what was measured. The lesson's recorded result, as recorded: the one read of the
 * authored test split on the owner's Mac on 28 December 2026 (`distilRecorded.json`, reduced
 * from phase 3's record by `server/tests/test_distil_page_record.py`). Every sentence is built
 * from its numbers; every rate goes through `PassRate`, every comparison through the shared
 * paired words, and one `IntervalChart` (with its table twin) sets the models side by side.
 *
 * It holds counts only: no test query and no answer to one appears here, so a person who has
 * not scored their own student has seen nothing that could steer their choices.
 */
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { IntervalChart, type IntervalRow, rateRow } from "../../components/IntervalChart";
import { PassRate } from "../../components/PassRate";
import type { Paired } from "../../components/passRateStats";
import { pairedWords } from "../../components/passRateWords";
import { TableScroll } from "../../components/TableScroll";
import type { Confusion, Copied, Rate, TokenView } from "./distilApi";
import { pipelineFlow, type RecordedPipeline } from "./distilFlow";
import recordedJson from "./distilRecorded.json";
import { countWord, keptCopiedLost, kOfN, listWords, OF, overSeeds, percentOf } from "./distilWords";
import { ConfusionMatrix, CopiedLimit, KeptCopiedLostTable, OutsideTable } from "./Outcomes";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";

interface RecordedModel { id: string; label: string; test: Rate; minus_teacher: Paired | null; teacher_written: Rate | null; agreement_with_teacher: Rate | null }

export interface RecordedResult extends RecordedPipeline {
  label: string; read_at: string; reads: number;
  teacher: { model: string; version: string; digest: string };
  student: { candidate: { name: string; preset: string; steps: number; dropout?: number } };
  seeds: number[]; soft_seeds: number[]; threads: number; training_rows: number; held_rows: number; test_n: number; dev_n: number;
  models: RecordedModel[]; median_hard_seed: number;
  comparisons: {
    teacher_minus_rule: Paired; word_counts_hard_minus_rule: Paired; word_counts_soft_minus_hard: Paired;
    gpt_hard_minus_word_counts_hard: Record<string, Paired>; gpt_hard_minus_rule: Record<string, Paired>;
    soft_minus_hard: { by_seed: Record<string, Paired>; sentence: string; note: string | null };
  };
  general_requests: Rate;
  per_label: Record<string, Record<string, Rate>>;
  per_tag: Record<string, Record<string, Rate>>;
  copied: { model: string; teacher_errors: number; same_wrong_label: number; other_wrong_label: number; right: number; both_wrong: number; expected_same_if_even: number };
  copied_by_model: Record<string, Copied>;
  confusion: Record<string, Confusion>;
  twenty_tokens: { model: string; recorded_on: string; set_id: string; about: string; lines: (TokenView & { text: string; request_sha256: string })[] };
  lost: Record<string, Record<string, { other: Rate; mean_top_probability: number }>>;
  trade: {
    gpt: { parameters: number; bytes_as_32_bit: number; processor: string; ms: { median: number; min: number; max: number }; threads: number;
      load_before: { load_1m: number; cores: number }; load_after: { load_1m: number; cores: number } };
    word_counts: { vocabulary: number; numbers: number; ms: { median: number; min: number; max: number } };
    teacher: { parameters: number; quantization: string; memory: { size: number; size_vram: number } | null;
      ollama_prompt_and_generation_ms: { median: number; min: number; max: number }; lab_clock_ms: { median: number; min: number; max: number } };
  };
  words: { test: { unseen: number; words: number }; held: { unseen: number; words: number }; how: string };
  development: { rule: string; chosen: string; candidates: { name: string; dev_right: number[]; median_dev_right: number; dev_n: number;
    held_right: number[]; held_n: number; seconds: number[]; threads: number }[] };
}

export const RECORDED = recordedJson as unknown as RecordedResult;

const model = (id: string) => RECORDED.models.find(entry => entry.id === id)!;
const hardSeeds = RECORDED.seeds.map(seed => model(`gpt-hard-seed-${seed}`));
const NAMES: Record<string, string> = {
  teacher: "the teacher", rule: "the keyword rule", "word-counts-hard": "the word counter", "gpt-hard": "the GPT student",
};

/** The figures the recorded paragraph gives, recomputed from the record (a test checks them). */
export function recordedLead(record: RecordedResult = RECORDED) {
  const get = (id: string) => record.models.find(entry => entry.id === id)!;
  const seeds = record.seeds.map(seed => get(`gpt-hard-seed-${seed}`));
  const held = seeds.map(entry => entry.teacher_written!.k);
  return {
    teacher: get("teacher").test.k, rule: get("rule").test.k, counterHard: get("word-counts-hard").test.k,
    counterSoft: get("word-counts-soft").test.k, gpt: seeds.map(entry => entry.test.k), untrained: get("gpt-untrained").test.k,
    heldLow: Math.min(...held), heldHigh: Math.max(...held), heldN: record.held_rows,
    unseenTest: percentOf(record.words.test.unseen, record.words.test.words), unseenHeld: percentOf(record.words.held.unseen, record.words.held.words),
  };
}

/**
 * The GPT student against the keyword rule, said in the lead in plain words, from the paired
 * verdicts of every seed (state review, 28 December 2026: the lead gave the counts only).
 */
export function gptAgainstRuleLead(verdicts: Record<string, Paired>): string {
  const all = Object.values(verdicts).map(paired => paired.verdict);
  const way = all.length > 0 && all.every(verdict => verdict === "b-more") ? "less" : all.length > 0 && all.every(verdict => verdict === "a-more") ? "more" : null;
  if (!way) return "Its seeds did not all differ from the keyword rule the same way; the comparisons below give each.";
  const seeds = all.length === 1 ? "at its one seed" : `at each of its ${countWord(all.length)} seeds`;
  return `So ${seeds} the GPT student was right ${way} often than the keyword rule on these queries.`;
}

function chartRows(): IntervalRow[] {
  const ids = ["teacher", "word-counts-hard", "word-counts-soft", "rule", ...RECORDED.seeds.map(seed => `gpt-hard-seed-${seed}`), "gpt-soft-seed-0", "gpt-untrained"];
  return ids.flatMap(id => {
    const entry = model(id);
    const label = id === `gpt-hard-seed-${RECORDED.median_hard_seed}` ? `${entry.label} (the median seed)` : entry.label;
    const row = rateRow({ id, label, right: entry.test.k, total: entry.test.n, unit: "cases", of: OF,
      interval: entry.test.low !== null && entry.test.high !== null ? { low: entry.test.low, high: entry.test.high, method: entry.test.method } : undefined });
    return row ? [row] : [];
  });
}

const interval = (rate: Rate) => rate.shown && rate.low !== null && rate.high !== null ? { low: rate.low, high: rate.high, method: rate.method } : undefined;

/** A rate the record keeps, through the shared component. */
export function RecordedRate({ rate }: { rate: Rate }) {
  return <PassRate right={rate.k} total={rate.n} unit="cases" of={OF} interval={interval(rate)} />;
}

export function RecordedSection() {
  const lead = recordedLead();
  const teacher = model("teacher");
  const c = RECORDED.comparisons;
  const median = model(`gpt-hard-seed-${RECORDED.median_hard_seed}`);
  const date = "28 December 2026";
  return <div className="dl-stack">
    <div className="dl-lead">
      <p className="dl-recorded-tag">Recorded on {date} on the owner’s Mac with {RECORDED.teacher.model} (Ollama {RECORDED.teacher.version}, digest {RECORDED.teacher.digest.slice(0, 8)}…{RECORDED.teacher.digest.slice(-4)}). Not this computer’s run today: nothing in this section comes from what this lab has done.</p>
      <p>
        On {formatCount(RECORDED.test_n)} search queries written for this lesson, not by the teacher, the <GlossaryTerm term="Teacher model">teacher</GlossaryTerm> was right on {lead.teacher}.
        A <GlossaryTerm term="Keyword rule">keyword rule</GlossaryTerm> was right on {lead.rule}.
        A <GlossaryTerm term="Word counter">word counter</GlossaryTerm> trained on the teacher’s {formatCount(RECORDED.training_rows)} labelled lines was right on {lead.counterHard} with <GlossaryTerm term="Hard labels">hard labels</GlossaryTerm> and {lead.counterSoft} with <GlossaryTerm term="Soft targets">soft targets</GlossaryTerm>.
        The lab’s small GPT, trained as the <GlossaryTerm term="Student model">student</GlossaryTerm> on the same lines, was right on {listWords(lead.gpt)} over three seeds; untrained, on {lead.untrained}.
        {" "}{gptAgainstRuleLead(c.gpt_hard_minus_rule)}
      </p>
      <p>
        On {lead.heldN} lines the teacher wrote and labelled itself, held back from training, the same GPT student was right on {lead.heldLow} to {lead.heldHigh}.
        So it did far better on the teacher’s own kind of line than on queries the teacher never wrote.
        One measured difference between the two: {lead.unseenTest} of the words in the test queries never occur in the training lines, against {lead.unseenHeld} of the words in the held-back lines.
      </p>
      <p className="dl-caption">What this rests on: one teacher, one set of {formatCount(RECORDED.training_rows)} training lines, {RECORDED.test_n} test queries read once, three seeds of one student setting chosen on {RECORDED.dev_n} development queries. Soft against hard rests on one seed.</p>
    </div>

    <IntervalChart rows={chartRows()} domain="rate" valueLabel="Share right"
      caption={`Right on the ${RECORDED.test_n} authored test queries, recorded ${date}, each with its 95% interval`}
      source="distilRecorded.json, from server/tests/fixtures/distil/students/final.json (the one read of the test split)" />

    <div className="dl-part">
      <h3>The comparisons, each on the same {RECORDED.test_n} queries</h3>
      <ul>
        <li>{pairedWords(c.teacher_minus_rule.verdict, { a: "the teacher", b: "the keyword rule", unit: "cases", of: OF })}</li>
        <li>{pairedWords(c.word_counts_hard_minus_rule.verdict, { a: "the word counter", b: "the keyword rule", unit: "cases", of: OF })}</li>
        <li>GPT student against the keyword rule: {overSeeds(c.gpt_hard_minus_rule, NAMES["gpt-hard"]!, NAMES.rule!)}</li>
        <li>GPT student against the word counter: {overSeeds(c.gpt_hard_minus_word_counts_hard, NAMES["gpt-hard"]!, NAMES["word-counts-hard"]!)}</li>
        <li>Soft targets against hard labels: {c.soft_minus_hard.sentence} {c.soft_minus_hard.note ? `(${c.soft_minus_hard.note}.)` : ""}</li>
      </ul>
      <p>
        The teacher itself: <RecordedRate rate={teacher.test} />. The median GPT student: <RecordedRate rate={median.test} />; on the teacher’s own held-back lines, <RecordedRate rate={median.teacher_written!} /> (graded against the teacher’s labels).
      </p>
    </div>

    <div className="dl-part">
      <h3>The whole pipeline, as it ran for this record</h3>
      <ProcessFlow label="From the teacher’s lines to one scoring read" record={pipelineFlow(RECORDED)} />
    </div>

    <details className="dl-details">
      <summary>By label, what each model kept, lost and copied, where each label went, what was lost outside the task and what it costs</summary>
      <RecordedDetail />
    </details>
  </div>;
}

/** Kept, lost and copied of the teacher for the recorded models, from their paired counts and copied records. */
export function recordedOutcomeRows() {
  const of = (id: string) => {
    const entry = model(id);
    const copied = RECORDED.copied_by_model[id];
    return { id, name: id === `gpt-hard-seed-${RECORDED.median_hard_seed}` ? `${entry.label} (the median seed)` : entry.label,
      here: null, recorded: entry.minus_teacher && copied ? keptCopiedLost(entry.minus_teacher, copied) : null };
  };
  return [of(`gpt-hard-seed-${RECORDED.median_hard_seed}`), of("word-counts-hard"), of("rule")];
}

/** The other hard seeds' copied counts, in words: "Seeds 0 and 2 gave the teacher's same wrong label on 11 and 12, against 5.3 and 5.2 if spread evenly." */
export function otherSeedsCopied(): string {
  const others = RECORDED.seeds.filter(seed => seed !== RECORDED.median_hard_seed);
  const copied = others.map(seed => RECORDED.copied_by_model[`gpt-hard-seed-${seed}`]!);
  if (others.length === 0) return "";
  return `${others.length === 1 ? "Seed" : "Seeds"} ${listWords(others)} gave the teacher’s same wrong label on ${listWords(copied.map(entry => entry.same_wrong_label))} of the teacher’s ${copied[0]!.teacher_errors} mistakes, against ${listWords(copied.map(entry => entry.expected_same_if_even === null ? "no figure" : entry.expected_same_if_even.toFixed(1)))} if spread evenly.`;
}

function RecordedDetail() {
  const shown = ["teacher", "rule", "word-counts-hard", `gpt-hard-seed-${RECORDED.median_hard_seed}`];
  const labels = Object.keys(RECORDED.per_label.teacher ?? {});
  const tags = Object.keys(RECORDED.per_tag.teacher ?? {});
  const copied = RECORDED.copied;
  const trade = RECORDED.trade;
  return <div className="dl-stack">
    <TableScroll label="Right per label and per tag, of the queries with that label or tag">
      <table className="data-table teaching-table">
        <caption>Right per label and per tag (recorded). A label has 30 queries, so its interval is about ±0.15 and gaps of a few queries cannot be told apart.</caption>
        <thead><tr><th scope="col">Label or tag</th>{shown.map(id => <th key={id} scope="col">{model(id).label}</th>)}</tr></thead>
        <tbody>
          {labels.map(label => <tr key={label}><th scope="row">{label}</th>{shown.map(id => <td key={id} className="dl-num">{kOfN(RECORDED.per_label[id]![label]!)}</td>)}</tr>)}
          {tags.map(tag => <tr key={tag}><th scope="row">tag: {tag}</th>{shown.map(id => <td key={id} className="dl-num">{kOfN(RECORDED.per_tag[id]![tag]!)}</td>)}</tr>)}
        </tbody>
      </table>
    </TableScroll>
    <p>
      <GlossaryTerm term="Copied mistakes">What it copied</GlossaryTerm>: the teacher got {copied.teacher_errors} of the queries wrong. On those, the median GPT student gave the teacher’s same wrong label on {copied.same_wrong_label}, another wrong label on {copied.other_wrong_label} and the right one on {copied.right}.
      If its {copied.both_wrong} wrong answers there were spread evenly over the six wrong labels, {copied.expected_same_if_even.toFixed(1)} would match the teacher’s (worked out, not measured).
      {" "}{otherSeedsCopied()}
    </p>
    <KeptCopiedLostTable rows={recordedOutcomeRows()} hereLabel={null} recordedLabel="Recorded, 28 December 2026"
      caption="What each model kept, lost and copied of the teacher, on the same test queries (recorded)" />
    <CopiedLimit rule={recordedOutcomeRows().find(row => row.id === "rule")!.recorded} />
    <ConfusionMatrix matrix={RECORDED.confusion.teacher!} name="The teacher" caption={`The teacher ${RECORDED.teacher.model}, recorded`} />
    <ConfusionMatrix matrix={RECORDED.confusion[`gpt-hard-seed-${RECORDED.median_hard_seed}`]!} name="The GPT student"
      caption={`The GPT student, hard labels, seed ${RECORDED.median_hard_seed} (the median), recorded`} />
    <OutsideTable caption="Labelled other outside the task, and how sure each model was (recorded)" rows={[
      { name: `Teacher ${RECORDED.teacher.model}`, kinds: RECORDED.lost.teacher ?? null },
      { name: "The word counter, hard labels", kinds: RECORDED.lost["word-counts-hard"] ?? null },
      ...RECORDED.seeds.map(seed => ({ name: `The GPT student, hard labels, seed ${seed}`, kinds: RECORDED.lost[`gpt-hard-seed-${seed}`] ?? null })),
      { name: "The GPT student, soft targets, seed 0", kinds: RECORDED.lost["gpt-soft-seed-0"] ?? null },
    ]} />
    <p>
      What it lost outside the task: the teacher labelled {kOfN(RECORDED.lost.teacher!.nonsense!.other)} nonsense strings as other; the GPT students {listWords(hardSeeds.map(entry => RECORDED.lost[entry.id]!.nonsense!.other.k))} of {RECORDED.lost.teacher!.nonsense!.other.n}, with a mean top probability of {listWords(hardSeeds.map(entry => RECORDED.lost[entry.id]!.nonsense!.mean_top_probability.toFixed(2)))}: they give a confident library label to strings they cannot read.
      The teacher passed <RecordedRate rate={RECORDED.general_requests} /> general requests by the code’s check; the students give a label only, by design.
    </p>
    <p>
      What it costs: the GPT student has {formatCount(trade.gpt.parameters)} parameters, {formatBytes(trade.gpt.bytes_as_32_bit)} as 32-bit numbers, and took a median of {trade.gpt.ms.median.toFixed(1)} ms a query ({trade.gpt.ms.min.toFixed(1)} to {trade.gpt.ms.max.toFixed(0)}) on the owner’s Mac’s processor, in one Python process with {trade.gpt.threads} threads, at a load average of {Math.round(trade.gpt.load_before.load_1m)} before and {Math.round(trade.gpt.load_after.load_1m)} after on {trade.gpt.load_before.cores} cores.
      The word counter keeps {formatCount(trade.word_counts.numbers)} numbers and took a median of {trade.word_counts.ms.median.toFixed(2)} ms.
      The teacher has {formatCount(trade.teacher.parameters)} parameters ({trade.teacher.quantization}, as Ollama reports), and Ollama reported a median of {Math.round(trade.teacher.ollama_prompt_and_generation_ms.median)} ms a query{trade.teacher.memory && trade.teacher.memory.size_vram === trade.teacher.memory.size ? " on its GPU runner" : ""}; the lab’s clock read {Math.round(trade.teacher.lab_clock_ms.median)} ms.
      They ran on different processors, so no ratio is given.
    </p>
  </div>;
}
