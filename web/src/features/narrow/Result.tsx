/**
 * One read of the authored test, drawn: the pass rule's two primary conclusions first, each with
 * the paired comparisons behind it in `pairedWords`' own words, then every arm against the rule
 * (an `IntervalChart` of differences with its table), counts by kind, the parts no arm should
 * offer for, completion, and Outpost's five recorded slips with each arm's offer, unscored.
 * Used for the recorded read (section 1) and a read made here (section 7). Every figure is the
 * server's; the page computes none.
 */
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { IntervalChart, pairedRow, type IntervalRow } from "../../components/IntervalChart";
import { PassRate } from "../../components/PassRate";
import type { Rate } from "../../components/passRateStats";
import { type PairedNames, pairedWords } from "../../components/passRateWords";
import { TableScroll } from "../../components/TableScroll";
import type { Against, ArmScore, CompletionArm, LookSummary, OutpostSlip, Verdict } from "./narrowApi";
import { armName, armNameAfter, conclusionWords, sent } from "./narrowWords";

export interface ReadResult {
  scores: Record<string, ArmScore>;
  against_rule: Record<string, Against>;
  verdicts: Record<string, Verdict>;
  right_beyond_limit: Record<string, number>;
  completion: { cases: number; words: number; arms: Record<string, CompletionArm> };
  outpost_slips: OutpostSlip[];
  looks_before: LookSummary;
  looks_after: LookSummary;
}

// Inside the shared sentences an arm is named as it reads mid-sentence: "the counted corrector, new words".
const names = (arm: string): PairedNames => ({ a: armNameAfter(arm), b: "the rule", unit: "cases", of: "slip" });
const PRIMARY = ["counted-new", "held-new"];

/** A rate through `PassRate`, with the server's interval. */
export function Rated({ rate, of }: { rate: Rate; of: string }) {
  return <PassRate right={rate.k} total={rate.n} unit="cases" of={of} interval={sent(rate)} />;
}

export function Conclusions({ result }: { result: ReadResult }) {
  return <ul className="nm-list">{PRIMARY.map(key => {
    const verdict = result.verdicts[key];
    if (!verdict) return <li key={key} className="nm-item">{armName(key)}: not scored.</li>;
    return <li key={key} className="nm-item">
      <p><strong>{conclusionWords(verdict.conclusion, key)}</strong></p>
      {verdict.note && <p>{verdict.note}</p>}
      <ul>{verdict.arms.map((arm, index) => {
        const paired = result.against_rule[arm];
        return <li key={arm}>{armName(arm)}: {paired ? pairedWords(paired.verdict, names(arm)) : "not scored"}{" "}
          On the development cases it was {verdictMargin(verdict.development_margins[index])}</li>;
      })}</ul>
    </li>;
  })}</ul>;
}

function verdictMargin(margin: number | undefined): string {
  if (margin === undefined) return "not scored.";
  if (margin === 0) return "right as often as the rule.";
  return margin > 0 ? `right on ${margin} more than the rule.` : `right on ${-margin} fewer than the rule.`;
}

export function ResultView({ result, slipsN, completionNote }: { result: ReadResult; slipsN: number; completionNote?: string }) {
  const arms = Object.keys(result.scores);
  const others = arms.filter(arm => arm !== "rule");
  // The chart holds the two primary comparisons (the counted corrector and the GPT held to the list, new words, by
  // seed); every other arm is in the table below and in words under "Every arm's comparison with the rule".
  const rows = others.filter(arm => arm === "counted-new" || arm.startsWith("held-new-")).map(arm => {
    const paired = result.against_rule[arm];
    return paired ? pairedRow({ id: arm, label: armName(arm), paired, names: names(arm) }) : null;
  }).filter((row): row is IntervalRow => row !== null);
  const rule = result.scores.rule;
  const kinds = rule ? Object.keys(rule.by_kind) : [];
  return <div className="nm-stack">
    <div className="nm-part">
      <h3>Each arm against the rule, on the {formatCount(slipsN)} authored slips</h3>
      {rule && <p>The rule was right on <Rated rate={rule.slips} of="slip" />.</p>}
      <IntervalChart rows={rows} domain="difference" caption="The two primary comparisons: share right minus the rule’s, on the same slips"
        valueLabel="Difference in share right" source="The one read: server/modellab/narrow/scoring.py test_scores, stats.paired" />
    </div>
    <div className="nm-part">
      <h3>Right on the slips, arm by arm</h3>
      <TableScroll label="Right on the authored slips, by arm">
        <table className="data-table teaching-table">
          <caption>Right on the authored slips, by arm (made like the generator’s kinds, and outside them)</caption>
          <thead><tr><th scope="col">Arm</th><th scope="col">All slips</th><th scope="col">Kinds the generator makes</th><th scope="col">Kinds it does not make</th><th scope="col">Offered another word</th><th scope="col">Offered nothing</th></tr></thead>
          <tbody>{arms.map(arm => { const score = result.scores[arm]!; return <tr key={arm}><th scope="row">{armName(arm)}</th>
            <td><Rated rate={score.slips} of="slip" /></td><td><Rated rate={score.generator} of="slip" /></td><td><Rated rate={score.outside} of="slip" /></td>
            <td className="nm-num">{score.said["another word"]}</td><td className="nm-num">{score.said.nothing}</td></tr>; })}</tbody>
        </table>
      </TableScroll>
      {kinds.length > 0 && <details className="nm-details">
        <summary>Right by kind of slip</summary>
        <TableScroll label="Right by kind of authored slip">
          <table className="data-table teaching-table">
            <caption>Right by kind of authored slip</caption>
            <thead><tr><th scope="col">Arm</th>{kinds.map(kind => <th key={kind} scope="col">{kind.replace("_", " ")}</th>)}</tr></thead>
            <tbody>{arms.map(arm => <tr key={arm}><th scope="row">{armName(arm)}</th>
              {kinds.map(kind => { const rate = result.scores[arm]!.by_kind[kind]; return <td key={kind} className="nm-num">{rate ? `${rate.k} of ${rate.n}` : "none"}</td>; })}</tr>)}</tbody>
          </table>
        </TableScroll>
      </details>}
    </div>
    {rule && <div className="nm-part">
      <h3>Where nothing should be offered, and what no arm sees</h3>
      <ul>
        <li>Clean queries whose words are each in one passage: the rule offered nothing on <Rated rate={rule.clean_rare} of="query" />.</li>
        <li>Nonsense strings: the rule offered nothing on <Rated rate={rule.nonsense.rate} of="string" />; {rule.nonsense.by_construction} of them hold no word the box asks about, so nothing is offered by construction.</li>
        <li>Clean queries of offerable words: the rule offered something on {rule.clean_offerable.offered} of {rule.clean_offerable.n}. A word in 2 or more passages is never asked about, by any arm.</li>
        <li><GlossaryTerm term="Real-word error">Real-word errors</GlossaryTerm>, a listed word typed for another: the rule offered something on {rule.real_word.offered} of {rule.real_word.n}. When the word typed is in 2 or more passages it is not asked about, so no arm here can correct it; these are not scored.</li>
      </ul>
      <p className="nm-caption">Right beyond the rule’s limit (a slip more edits from its word than the rule allows): {Object.entries(result.right_beyond_limit).map(([arm, n]) => `${armName(arm)} ${n}`).join("; ") || "none recorded"}.</p>
    </div>}
    <details className="nm-details">
      <summary>Every arm’s comparison with the rule, in words</summary>
      <ul>{others.map(arm => { const paired = result.against_rule[arm]; return <li key={arm}>{armName(arm)}: {paired ? `${pairedWords(paired.verdict, names(arm))}${paired.over_words ? ` Resampled over words, the difference ran from ${paired.over_words[1].toFixed(3)} to ${paired.over_words[2].toFixed(3)}.` : ""}` : "not scored"}</li>; })}</ul>
    </details>
    <Completion completion={result.completion} note={completionNote} />
    <OutpostSlips slips={result.outpost_slips} />
    <p className="nm-caption">Looks at the authored test before this read: {result.looks_before.looked} of {result.looks_before.cases} items had been looked at (most {result.looks_before.most}); after it, {result.looks_after.looked} (most {result.looks_after.most}).</p>
  </div>;
}

function Completion({ completion, note }: { completion: ReadResult["completion"]; note?: string }) {
  const arms = Object.keys(completion.arms);
  if (arms.length === 0) return null;
  return <div className="nm-part">
    <h3>Completing the last word</h3>
    <p>For each test word, its beginnings from 2 letters to one letter short of the word: {formatCount(completion.cases)} beginnings of {formatCount(completion.words)} words. Only the rule’s <GlossaryTerm term="Prefix index">prefix index</GlossaryTerm> and a counted three-letter model complete; the GPT is not trained for it.</p>
    <TableScroll label="Completion, right first and in the first three">
      <table className="data-table teaching-table">
        <caption>Completion: the word first, and among the first three (<GlossaryTerm term="Correct at k">correct at 1 and at 3</GlossaryTerm>)</caption>
        <thead><tr><th scope="col">Arm</th><th scope="col">First</th><th scope="col">In the first three</th><th scope="col">Letters saved, mean</th></tr></thead>
        <tbody>{arms.map(arm => { const entry = completion.arms[arm]!; return <tr key={arm}><th scope="row">{arm === "rule" ? "The prefix index" : arm === "counted-new" ? "Counted three-letter model, new words" : armName(arm)}</th>
          <td><Rated rate={entry.at_1} of="beginning" /></td><td><Rated rate={entry.at_3} of="beginning" /></td>
          <td className="nm-num">{entry.letters_saved.mean === null ? "none" : entry.letters_saved.mean.toFixed(1)}</td></tr>; })}</tbody>
      </table>
    </TableScroll>
    {note && <p className="nm-warn">{note}</p>}
  </div>;
}

function OutpostSlips({ slips }: { slips: OutpostSlip[] }) {
  if (slips.length === 0) return null;
  const arms = Object.keys(slips[0]!.offers);
  return <div className="nm-part">
    <h3>Outpost’s five recorded slips, not scored</h3>
    <p>The slips this repository records from Outpost: {slips.filter(slip => slip.source.startsWith("Outpost")).length} from its own tests, written by its developer, and the rest from the owner’s own typing. They are not scored: they were written for Outpost’s libraries, not the sample, and {slips.filter(slip => slip.meant_listed === 0).length} of the {slips.length} words they meant are in no line of the sample.</p>
    <TableScroll label="Outpost's recorded slips and each arm's offer">
      <table className="data-table teaching-table">
        <caption>Outpost’s recorded slips and each arm’s offer (“nothing” when none)</caption>
        <thead><tr><th scope="col">Typed</th><th scope="col">Meant</th><th scope="col">Passages holding it</th>{arms.map(arm => <th key={arm} scope="col">{armName(arm)}</th>)}</tr></thead>
        <tbody>{slips.map(slip => <tr key={slip.query}><td>{slip.query}</td><td>{slip.meant}</td><td className="nm-num">{slip.meant_listed}</td>
          {arms.map(arm => <td key={arm}>{slip.offers[arm] ?? "nothing"}</td>)}</tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}
