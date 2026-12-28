/**
 * Section 9's recorded example: the lab's own runs (`interventionsEvidence.json`), labelled as
 * different models from the one chosen in section 1. Tables of what each run's maps showed and
 * sentences built from them by `recordedEvidence.ts`; nothing here is measured on the person's model.
 * No time is shown: the runs were made on a computer shared with other work, so their times say
 * how busy it was, not how long the work takes.
 */
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { placeName } from "./copyingWords";
import { CHECK_NAMES } from "./PairChecks";
import { earlierMapSentence, earlierSentence, EVIDENCE, formSentence, probeSentence, strongCells, topHead, type Evidence } from "./recordedEvidence";
import { three } from "./sentences";

const FORM = { fixed: "Fixed", varying: "Varying" } as const;
const checkNames = (failed: string[]) => failed.length ? failed.map(name => CHECK_NAMES[name] ?? name.replaceAll("_", " ")).join(", ") : "none";
const shown = (text: string) => text.replaceAll("\n", "⏎");

export function RecordedRuns({ evidence = EVIDENCE }: { evidence?: Evidence }) {
  const runs = evidence.copying;
  const sample = evidence.sample;
  const labels = runs[0]?.average.position_labels ?? [];
  const date = new Date(`${evidence.made_on}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
  return <div className="intervene-part">
    <p>These are the lab’s own runs, made on {date} on the processor of the computer the lab is developed on ({evidence.cores} cores), through Train and this page’s own routes. They are different models from the one chosen in section 1. One run is one run: another seed, or another computer, may give other numbers.</p>
    <h4>The copying task, Tiny preset, the suggested settings</h4>
    {(["fixed", "varying"] as const).map(form => formSentence(runs, form)).filter(Boolean).map(sentence => <p key={sentence}>{sentence}</p>)}
    <p>That is where these runs needed the clean vector, on these written pairs: {runs.length} runs of one task at one size. It is not a description of how a model copies, and it names no part of the model as the one that does.</p>
    {probeSentence(runs) && <p>{probeSentence(runs)}</p>}
    <TableScroll label="The lab's own copying-task runs">
      <table className="data-table teaching-table intervene-recorded">
        <caption>Each run: its settings, validation loss, written pairs usable, where the averaged residual stream restores 0.5 or more, and the head that restores most on average</caption>
        <thead><tr><th scope="col">Form</th><th scope="col">Seed</th><th scope="col">Updates, learning rate</th><th scope="col">Validation loss</th><th scope="col">Usable pairs</th><th scope="col">Averaged residual stream, 0.5 or more</th><th scope="col">Head, largest mean</th></tr></thead>
        <tbody>{runs.map(run => {
          const mean = run.average.resid.mean;
          const heads = run.average.heads.mean;
          const head = heads ? topHead(heads) : null;
          return <tr key={`${run.form}-${run.seed}`}>
            <th scope="row">{FORM[run.form]}</th>
            <td className="intervene-num">{run.seed}</td>
            <td className="intervene-num">{formatCount(run.settings.steps)}, {run.settings.learning_rate}</td>
            <td className="intervene-num">{run.validation_loss.toFixed(3)}</td>
            <td className="intervene-num">{run.average.usable} of {run.average.pairs}</td>
            <td className="intervene-wide">{mean ? strongCells(mean).map(cell => `${run.average.resid.rows[cell.row]}, ${placeName(cell.col, labels)}: ${three(cell.value)}`).join("; ") : "not drawn"}</td>
            <td>{head ? `block ${head.layer}, head ${head.head}: ${three(head.value)}` : "not drawn"}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <p className="intervene-caption">Restored shares are means over the usable written pairs. The changed letter is at position {runs[0]?.probe.label_position ?? 4}, the last position is the third copied letter. Shares do not add up.</p>
    <h4>A Small model on the built-in sample</h4>
    <p>The Small preset ({sample.settings.n_layer} layers, {sample.settings.n_head} <GlossaryTerm term="Attention heads">heads</GlossaryTerm>, {sample.settings.n_embd} wide) trained with Train’s defaults ({formatCount(sample.settings.steps)} updates at a learning rate of {sample.settings.learning_rate}) on the built-in sample with a character <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm>, to validation <GlossaryTerm term="Loss">loss</GlossaryTerm> {sample.validation_loss.toFixed(3)}. Three pairs written by hand, each with one letter changed, were checked; then the lab searched one-token changes of each clean prompt.</p>
    <TableScroll label="Pairs on the Small sample run">
      <table className="data-table teaching-table intervene-recorded">
        <caption>Each hand-written pair: the checks it failed, its margin gap, and what Suggest a corrupted prompt found for its clean prompt (⏎ is a newline)</caption>
        <thead><tr><th scope="col">Clean</th><th scope="col">Corrupted</th><th scope="col">Checks failed</th><th scope="col">Gap</th><th scope="col">Search: tried, changed the top token, largest gap</th><th scope="col">Offered</th></tr></thead>
        <tbody>{sample.pairs.map(pair => <tr key={pair.clean}>
          <th scope="row" className="intervene-quote">{shown(pair.clean)}</th>
          <td className="intervene-quote">{shown(pair.corrupted)}</td>
          <td>{checkNames(pair.failed)}</td>
          <td className="intervene-num">{pair.margins ? three(pair.margins.gap) : "not measured"}</td>
          <td className="intervene-num">{formatCount(pair.suggestion.tried)}, {formatCount(pair.suggestion.changed_top)}, {pair.suggestion.largest_gap === null ? "none" : three(pair.suggestion.largest_gap)}</td>
          <td className="intervene-quote">{pair.suggestion.best ? `“${shown(pair.suggestion.best.text)}” (gap ${three(pair.suggestion.best.gap)})` : "none"}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {sample.suggested_map?.map && <p>Rows are the residual stream after the <GlossaryTerm term="Embedding">embeddings</GlossaryTerm> and after each block. {suggestedSentence(sample)}</p>}
    {earlierSentence(sample) && <p>{earlierSentence(sample)}</p>}
    {earlierMapSentence(sample) && <p>{earlierMapSentence(sample)}</p>}
  </div>;
}

/** What the map of the first offered corrupted prompt showed: where copying the residual stream restored 0.5 or more. */
function suggestedSentence(sample: Evidence["sample"]): string {
  const found = sample.suggested_map!;
  const map = found.map!;
  const strong = strongCells(map.resid.restored);
  const columns = [...new Set(strong.map(cell => cell.col))];
  const cells = columns.length === 1 && strong.length === map.resid.rows.length
    ? [`position ${columns[0]} on every row (${join3(strong.map(cell => three(cell.value)))})`]
    : strong.map(cell => `${map.resid.rows[cell.row]}, position ${cell.col} (${three(cell.value)})`);
  const last = map.resid.restored[0]!.length - 1;
  const offered = sample.pairs.find(pair => pair.clean === found.clean)?.suggestion.best;
  const lastOnly = strong.length > 0 && offered?.position === last && columns.length === 1 && columns[0] === last;
  return `Mapped with the first offered corrupted prompt, “${shown(found.corrupted)}” (margin gap ${three(map.margins.gap)}), copying the residual stream restored 0.5 or more ${cells.length ? `only at ${cells.join("; ")}` : "at no site"}.${lastOnly ? " That change is of the last token: the one position where the two prompts differ is the one the scores are read from, so copying any row there brings the answer back by construction. This map shows nothing about how the model reaches its answer; it is here because it is what the search offered." : ""}`;
}

/** "1.000 each" when every value prints the same, else the values in order. */
function join3(values: string[]): string {
  return new Set(values).size === 1 ? `${values[0]} each` : values.join(", ");
}
