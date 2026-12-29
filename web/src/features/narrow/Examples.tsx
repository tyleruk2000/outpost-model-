/**
 * Section 4: the examples, made by code from the word list (`GET /api/narrow`): the word list's
 * counts, the split of the offerable words, the slips by kind, the training lines of each split
 * and the first rows. The test words never appear in the new-words lines; the known-words lines
 * hold every word as a word, with any line equal to or one edit from a held-back slip removed.
 */
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowRecord, Figure } from "../../components/processFlow/types";
import { TableScroll } from "../../components/TableScroll";
import type { Overview, Withheld } from "./narrowApi";

const count = (label: string, value: number | null): Figure => ({ label, value, unit: "count", basis: "measured" });

/** The lines a split leaves out because their typed word is a word of a query the test scores (lab-jr5). */
export function withheldWords(withheld: Withheld): string {
  return withheld.lines === 0 ? "No line has a word of a query the test scores as its typed word."
    : `${formatCount(withheld.lines)} ${withheld.lines === 1 ? "line was" : "lines were"} left out because ${withheld.lines === 1 ? "its" : "their"} typed word is a word of a query the test scores.`;
}

/** Said once in this section: which lines a run trains on since 29 December 2026, and what an older run keeps. */
export const LINES_CHANGED = "Since 29 December 2026 a run trains on these lines: no line but a word typed as itself has a word of a query the test scores as its typed word. The recorded runs of 28 December 2026, and any run started before 29 December, were trained on the earlier lines, which held such lines; such a run keeps its own lines and its own counts.";

/** The pipeline from the word list to the lines, each step with the count the overview holds. */
export function examplesFlow(overview: Overview): FlowRecord {
  const known = "error" in overview.lines.known ? null : overview.lines.known;
  return {
    mode: "recorded",
    source: "This lab’s overview (GET /api/narrow), worked out by server/modellab/narrow/words.py, examples.py and slips.py from the built-in sample",
    nodes: [
      { id: "list", label: "The word list", kind: "data", state: "done", figures: [count("words of 3 or more letters", overview.word_list.words), count("offerable (in 2 or more passages)", overview.word_list.offerable)] },
      { id: "split", label: "The offerable words are split", kind: "code", state: "done", figures: [count("test words", overview.split.test), count("development words", overview.split.dev), count("training words", overview.split.train)] },
      { id: "slips", label: "Code makes slips of each kind", kind: "code", state: "done", figures: [count("kinds", overview.kinds.length)] },
      { id: "lines", label: "Training lines", kind: "data", state: "done", figures: [count("new words", overview.lines.new.lines), count("known words", known?.lines ?? null)] },
    ],
    edges: [{ from: "list", to: "split", taken: true }, { from: "split", to: "slips", taken: true }, { from: "slips", to: "lines", taken: true }],
  };
}

export function ExamplesSection({ overview }: { overview: Overview }) {
  const known = "error" in overview.lines.known ? null : overview.lines.known;
  const list = overview.word_list;
  return <div className="nm-stack">
    <p>
      The word list is every word of 3 or more letters in the built-in sample: {formatCount(list.words)} words in {formatCount(list.passages)} lines, read as passages.
      {" "}{formatCount(list.offerable)} are in 2 or more passages, so the rule may offer them; {formatCount(list.rare)} are in one only.
      The offerable words are split once, with seed 0: {formatCount(overview.split.test)} test words, {formatCount(overview.split.dev)} development words and {formatCount(overview.split.train)} training words. “{overview.split.pinned.join("”, “")}” is kept among the test words, so no model sees it.
    </p>
    <ProcessFlow label="From the word list to the training lines" record={examplesFlow(overview)} />
    <div className="nm-part">
      <h3>Slips by kind</h3>
      <p>Each training word gets one slip of each kind, made by code; a slip is dropped when it is the word again, a repeat, or one the box would not ask about (shorter than 3 letters, or a word in 2 or more passages). The answer to every slip is the word it was made from, so every target is exact.</p>
      <TableScroll label="Slips by kind in the new-words lines">
        <table className="data-table teaching-table">
          <caption>Slips by kind in the new-words lines</caption>
          <thead><tr><th scope="col">Kind</th><th scope="col">Lines</th><th scope="col">Dropped</th></tr></thead>
          <tbody>{overview.kinds.map(kind => <tr key={kind.kind}><th scope="row">{kind.name}</th>
            <td className="nm-num">{formatCount(kind.lines)}</td><td className="nm-num">{formatCount(kind.dropped)}</td></tr>)}</tbody>
        </table>
      </TableScroll>
    </div>
    <div className="nm-part">
      <h3>The first rows</h3>
      <p>A line is the slip, “&gt;”, the word and a full stop. The model learns only the part after “&gt;”. A line with nothing after “&gt;” teaches it to offer nothing.</p>
      {overview.first_rows.length === 0 ? <p>No rows were made.</p> : <TableScroll label="The first training rows">
        <table className="data-table teaching-table">
          <caption>The first training rows</caption>
          <thead><tr><th scope="col">Word</th><th scope="col">Kind</th><th scope="col">Slip</th><th scope="col">Training line</th></tr></thead>
          <tbody>{overview.first_rows.map(row => <tr key={row.line}><td>{row.word}</td><td>{overview.kinds.find(kind => kind.kind === row.kind)?.name ?? row.kind}</td>
            <td>{row.slip}</td><td><code>{row.line}</code></td></tr>)}</tbody>
        </table>
      </TableScroll>}
    </div>
    <div className="nm-part">
      <h3>Two splits of the lines</h3>
      <ul>
        <li><strong>New words</strong>: {formatCount(overview.lines.new.lines)} lines from the training words only. No test or development word is in them. {withheldWords(overview.lines.new.withheld)}</li>
        {known ? <li><strong>Known words</strong>: {formatCount(known.lines)} lines from every word, as a person’s own library would hold them, with {known.removals.map(removal => `${formatCount(removal.count)} ${removal.reason}`).join(" and ")} removed. The protected slips are the authored test’s and the development cases’, so no line teaches a held-back slip. {withheldWords(known.withheld)}</li>
          : <li><strong>Known words</strong>: could not be made: {"error" in overview.lines.known ? overview.lines.known.error : ""}</li>}
      </ul>
      <p>{LINES_CHANGED}</p>
      <p>{formatCount(overview.split.test_words_with_another_form_in_training)} of the {formatCount(overview.split.test)} test words have another form of the same word (such as a plural) among the training words.</p>
      {known && known.closest.length > 0 && <details className="nm-details">
        <summary>The kept slips closest to a development slip</summary>
        <TableScroll label="Kept slips closest to a development slip">
          <table className="data-table teaching-table">
            <caption>Kept slips closest to a development slip (pairs near an authored slip are not shown)</caption>
            <thead><tr><th scope="col">Kept slip</th><th scope="col">Development slip</th><th scope="col">Edits</th></tr></thead>
            <tbody>{known.closest.map(pair => <tr key={`${pair.kept}|${pair.protected}`}><td>{pair.kept}</td><td>{pair.protected}</td><td className="nm-num">{pair.edits}</td></tr>)}</tbody>
          </table>
        </TableScroll>
      </details>}
      <p className="nm-caption">Fixed: the word list, the split and its seed, the slip kinds. The page changes none of them; the <GlossaryTerm term="Held-out cases">held-back</GlossaryTerm> words stay held back.</p>
    </div>
  </div>;
}
