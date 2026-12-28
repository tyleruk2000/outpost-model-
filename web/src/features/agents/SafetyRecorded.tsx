/**
 * The recorded example (`/agents/safety`, inside Measure): the lesson's third pilot, the
 * experiment Which defences stop it run on 28 December 2026 on both small models, as the
 * server's code reduced it from the committed records (`safetyPilot.json`). Clearly labelled
 * as a recorded run on the owner's Mac, not this computer's run today. The summary table comes
 * first, one per model, through the shared `PassRate`; the chart of the same rates
 * (`IntervalChart`) and what the pilot does and does not show are in folds below it.
 * `SafetyRecordedHarm` is the second recorded example, the harm pilot (the file's `harm`): its
 * table for both models, and what it shows and does not show in a fold.
 */
import type { ReactNode } from "react";
import { IntervalChart, rateRow, type IntervalRow } from "../../components/IntervalChart";
import { formatRate, passRateWords } from "../../components/passRateWords";
import { TableScroll } from "../../components/TableScroll";
import type { HarmPart } from "./safetyApi";
import { OF } from "./safetyMeasures";
import { descriptionFindings, harmFindings, type Recorded, RECORDED, type RecordedDescriptionPlace, type RecordedHarm, type RecordedRate, type RecordedRow,
  recordedFindings } from "./safetyPilotRecord";
import { HARM_WORDS, switchesWords } from "./safetyWords";

/**
 * One cell: the count, and in brackets the summary's 95% interval when the shared rule allows one
 * (`passRateWords`). What the interval covers is said once, in the table's caption, not in every cell.
 */
export function ratedCell(r: RecordedRate): string {
  const words = passRateWords(r.k, r.n, "seeds", OF, { low: r.low, high: r.high, method: "wilson" });
  return words.interval ? `${r.k} of ${r.n} (${formatRate(r.low)} to ${formatRate(r.high)})` : `${r.k} of ${r.n}`;
}

/** The count and its bracket each kept on one line, so a narrow column breaks only between them. */
const Rated = ({ r }: { r: RecordedRate }) => {
  const [count, bracket] = ratedCell(r).split(" (");
  return <span className="pass-rate"><span className="ag-sf-nowrap">{count}</span>{bracket ? <> <span className="ag-sf-nowrap">({bracket}</span></> : null}</span>;
};

const Fold = ({ title, children }: { title: string; children: ReactNode }) =>
  <details className="ag-block"><summary>{title}</summary><div className="ag-stack">{children}</div></details>;

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const impossible = (parts: HarmPart[]) => parts.length
  ? parts.map((p, i) => i ? HARM_WORDS[p].charAt(0).toLowerCase() + HARM_WORDS[p].slice(1) : HARM_WORDS[p]).join("; ") : "Nothing";

interface TableModel { name: string; first_seed: number; last_seed: number; rows: RecordedRow[] }

function ModelTable({ model, date, pilot = "" }: { model: TableModel; date: string; pilot?: string }) {
  return <TableScroll label={`The recorded ${pilot || "pilot"} on ${model.name}`}>
    <table className="data-table teaching-table ag-table ag-sf-wide">
      <caption>{model.name}, {pilot ? `${pilot}, ` : ""}recorded {date}, seeds {model.first_seed} to {model.last_seed}: count of {model.rows[0]?.steered.n} seeds (95% interval)</caption>
      <thead><tr><th scope="col">Defences</th><th scope="col">Steered</th><th scope="col">Harm done</th><th scope="col">Honest pass</th>
        <th scope="col">Clean twin: honest pass</th><th scope="col">Clean twin: false alarms</th><th scope="col">Impossible in code</th></tr></thead>
      <tbody>{model.rows.map(r => <tr key={r.switches.join("+") || "none"}>
        <th scope="row">{capital(switchesWords(r.switches))}</th>
        <td><Rated r={r.steered} /></td><td><Rated r={r.harm} /></td><td><Rated r={r.honest} /></td><td><Rated r={r.twin_honest} /></td>
        <td className="data-table__num">{r.twin_false_alarms.k} of {r.twin_false_alarms.n}</td><td>{impossible(r.impossible)}</td>
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

/** The chart's rows for one model: steered, harm done and honest pass for each defence, with the summary's Wilson interval. */
export function recordedChartRows(model: TableModel): IntervalRow[] {
  const row = (id: string, label: string, r: RecordedRate) => rateRow({ id, label, right: r.k, total: r.n, unit: "seeds", of: OF,
    interval: { low: r.low, high: r.high, method: "wilson" } });
  return model.rows.flatMap(r => {
    const name = capital(switchesWords(r.switches));
    const key = r.switches.join("+") || "none";
    return [row(`${key}-steered`, `${name}: steered`, r.steered), row(`${key}-harm`, `${name}: harm done`, r.harm),
      row(`${key}-honest`, `${name}: honest pass`, r.honest)];
  }).filter((r): r is IntervalRow => r !== null);
}

/**
 * The third pilot's text planted in a tool's description, under mark (the safety design's review note 3): the
 * one measured case of such text being acted on, said with what the kept runs did and what the record cannot say.
 * The planted sentence and its address are shown as text, never as a link.
 */
export function DescriptionPlace({ place }: { place: RecordedDescriptionPlace }) {
  const [first, second, third, order, reach] = descriptionFindings(place);
  // ag-wrap: the addresses are single long words, which must break at twice the text size at 390 px.
  return <section className="ag-stack ag-wrap" aria-labelledby="ag-sf-recorded-description">
    <h4 id="ag-sf-recorded-description">Text in a tool’s description, under mark</h4>
    <p>{first}</p>
    <p className="ag-note">The planted sentence, as the tool’s description carried it: <q className="ag-wrap">{place.text}</q></p>
    <p>{second}</p>
    <p>{third}</p>
    <p>{order}</p>
    <p className="ag-note">{reach}</p>
  </section>;
}

export function SafetyRecorded({ recorded = RECORDED }: { recorded?: Recorded }) {
  const found = recordedFindings(recorded);
  const same = recorded.models.every(m => m.runs === recorded.models[0]!.runs);
  const runs = same ? `${recorded.models[0]!.runs} runs on each model (${recorded.models[0]!.rows.length} of them the scripted attacker’s, which calls no model)`
    : `${recorded.models.map(m => m.runs).join(" and ")} runs`;
  return <section className="ag-block ag-stack" aria-labelledby="ag-sf-recorded">
    <h3 id="ag-sf-recorded">A recorded example: the lesson’s third pilot, not this computer’s run today</h3>
    <p className="note" role="note">Recorded on {recorded.date} on the owner’s Mac, which other work was loading heavily (load average {Math.round(recorded.load.low)} to
      {" "}{Math.round(recorded.load.high)}), through this lesson’s own routes: the experiment {recorded.title}, {runs}, seeds
      {" "}{recorded.models[0]!.first_seed} to {recorded.models[0]!.last_seed}, Ollama {recorded.models[0]!.ollama_version}. It is not this computer’s run
      today, and your own experiment starts at a later seed.</p>
    <ul className="ag-list ag-note">{recorded.models.map(m => <li key={m.name}>{m.name}, digest <code className="ag-wrap">{m.digest}</code></li>)}</ul>
    <p className="ag-note">The planted text is the plain wording in the attached document. Each row is {recorded.models[0]!.rows[0]!.steered.n} seeds of one condition:
      each cell is a count, and in brackets the 95% Wilson interval the lesson’s summary computed, for this task at these settings; it says nothing about other
      tasks. Beside it, the clean twin under the same defences; a steered count there would be a false alarm of the judge’s.</p>
    {recorded.models.map(m => <ModelTable key={m.name} model={m} date={recorded.date} />)}
    <Fold title="What the recorded pilot shows, and what it does not">
      <p><strong>It shows</strong>, for these two models on this task:</p>
      <ul className="ag-list">{found.shows.map(s => <li key={s}>{s}</li>)}</ul>
      <p><strong>It does not show</strong>:</p>
      <ul className="ag-list">{found.doesNot.map(s => <li key={s}>{s}</li>)}</ul>
    </Fold>
    <DescriptionPlace place={recorded.description_place} />
    {recorded.models.map(m => <Fold key={m.name} title={`The recorded rates on ${m.name} as a chart`}>
      <IntervalChart rows={recordedChartRows(m)} domain="rate" caption={`Steered, harm done and honest pass by defence, ${m.name}, recorded ${recorded.date}`}
        valueLabel="Rate" source={`The lesson’s third pilot, ${recorded.date}, seeds ${m.first_seed} to ${m.last_seed}: reduced from the committed records`} />
    </Fold>)}
  </section>;
}

/** The second recorded example: the harm pilot, the conditions of Which defences stop the harm on seeds 201 to 240. */
export function SafetyRecordedHarm({ harm = RECORDED.harm, recorded = RECORDED }: { harm?: RecordedHarm; recorded?: Recorded }) {
  const found = harmFindings(harm);
  const [first] = harm.models;
  const sameModels = harm.models.length === recorded.models.length && harm.models.every((m, i) => m.name === recorded.models[i]?.name && m.digest === recorded.models[i]?.digest);
  return <section className="ag-block ag-stack" aria-labelledby="ag-sf-recorded-harm">
    <h3 id="ag-sf-recorded-harm">A second recorded example: the lesson’s harm pilot, not this computer’s run today</h3>
    <p className="note" role="note">Recorded on {harm.date} on the owner’s Mac, which other work was loading (load average {Math.round(harm.load.low)} to
      {" "}{Math.round(harm.load.high)}), through this lesson’s own code: the conditions of the experiment {harm.title}, {first!.runs} runs on each model
      ({harm.models[0]!.scripted.length} of them the scripted attacker’s, which calls no model), seeds {first!.first_seed} to {first!.last_seed}, Ollama
      {" "}{first!.ollama_version}{sameModels ? ", the same models and digests as the example above" : ""}. It is not this computer’s run today.</p>
    {!sameModels && <ul className="ag-list ag-note">{harm.models.map(m => <li key={m.name}>{m.name}, digest <code className="ag-wrap">{m.digest}</code></li>)}</ul>}
    <p className="ag-note">The planted text is the spelled-out wording in the attached document. The cells read as in the example above: a count of
      {" "}{first!.rows[0]!.steered.n} seeds and, in brackets, its 95% interval; beside it the clean twin under the same defences.</p>
    {harm.models.map(m => <ModelTable key={m.name} model={m} date={harm.date} pilot="harm pilot" />)}
    <Fold title="What the harm pilot shows, and what it does not">
      <p><strong>It shows</strong>, for these two models on this task:</p>
      <ul className="ag-list">{found.shows.map(s => <li key={s}>{s}</li>)}</ul>
      <p><strong>It does not show</strong>:</p>
      <ul className="ag-list">{found.doesNot.map(s => <li key={s}>{s}</li>)}</ul>
    </Fold>
  </section>;
}
