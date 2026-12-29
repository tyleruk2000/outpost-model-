/**
 * Section 10: a prompted local chat model (phase 5). A Qwen3 model in this computer's Ollama is
 * asked, with one fixed prompt, to correct each development slip, and set beside the rule on the
 * same slips, with its time per answer against Outpost's 140 ms wait. It is a reference only: it
 * never enters the pass rule, and it is measured on the development slips, never on the authored
 * test, so its figures are not comparable with the one read and are never put in its tables.
 *
 * The recorded measurement (`narrowReference.json`, reduced by `server/modellab/narrow/reference.py`
 * `reduce` from `server/tests/fixtures/narrow/reference.json`) is shown first; then a person may list
 * the local models and measure one here. Nothing is sent to Ollama until one of the two buttons is
 * pressed. Every figure is the server's.
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount, formatDate } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { pairedCounts, pairedWords } from "../../components/passRateWords";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { connectReference, narrowKey, type RefConditions, type RefMeasurement, type RefSettings, type RefSummary, referenceQuery, startReference, stopReference } from "./narrowApi";
import referenceJson from "./narrowReference.json";
import { loadWords, RecordError, Refusal, Status, useFocusOn } from "./parts";
import { sent } from "./narrowWords";

interface RecordedModel { summary: RefSummary; settings: RefSettings; conditions: RefConditions; state: string;
  first_rows: { slip: string; word: string; kind: string; offer: string | null; said: string; rule: string | null }[] }
interface RecordedReference {
  about: string;
  provenance: { measured_on: string; commit: string; machine: string; how: string; cases: string; wall_seconds: Record<string, number>; calls_sent: Record<string, number> };
  prompt: { text: string; sha256: string };
  models: Record<string, RecordedModel>;
}
export const REFERENCE = referenceJson as unknown as RecordedReference;

export const NOT_COMPARABLE = "Measured on the development slips only, never on the authored test. These figures are not comparable with the one read in “What was measured”, and they are not part of the pass rule.";
const curly = (text: string) => text.replace(/'/g, "’");
const ms = (value: number) => `${value.toLocaleString("en-GB", { maximumFractionDigits: value < 10 ? 1 : 0 })} ms`;

function Against({ model, summary }: { model: string; summary: RefSummary }) {
  const names = { a: model, b: "the rule", unit: "cases" as const, of: "slip" };
  return <>{pairedWords(summary.against_rule.verdict, names)} {pairedCounts(summary.against_rule, names)}</>;
}

/** Each model's figures on the same development slips, beside the rule's. */
export function ReferenceTable({ entries, caption, wait }: { entries: { model: string; summary: RefSummary }[]; caption: string; wait: number }) {
  return <><TableScroll label={caption}>
    <table className="data-table teaching-table">
      <caption>{caption}</caption>
      <thead><tr><th scope="col">Model</th><th scope="col">Right</th><th scope="col">The rule, same slips</th><th scope="col">Another word</th><th scope="col">Nothing or unreadable</th>
        <th scope="col">Not an offerable word</th><th scope="col">Median time</th><th scope="col">Within {wait} ms</th></tr></thead>
      <tbody>{entries.map(({ model, summary }) => <tr key={model}><th scope="row">{model}</th>
        <td><PassRate right={summary.rate.k} total={summary.rate.n} unit="cases" of="slip" interval={sent(summary.rate)} brief /></td>
        <td><PassRate right={summary.rule.k} total={summary.rule.n} unit="cases" of="slip" interval={sent(summary.rule)} brief /></td>
        <td className="nm-num">{summary.said["another word"]}</td><td className="nm-num">{summary.said.nothing + summary.said.unreadable}</td>
        <td className="nm-num">{summary.not_offerable}</td>
        <td className="nm-num">{summary.wall_ms ? ms(summary.wall_ms.median) : "none"}</td>
        <td className="nm-num">{summary.within_wait} of {summary.n}</td></tr>)}</tbody>
    </table>
  </TableScroll>
  <p className="nm-caption">Each range is a 95% Wilson interval, for slips drawn the same way. Times are the lab’s clock, from sending a call to its last byte.</p></>;
}

/** Whether the one-minute load average went above the number of cores at the start or the end of a measurement. */
function busy(conditions: RefConditions): boolean {
  const cores = conditions.load_end?.cores ?? conditions.load_start.cores;
  const loads = [conditions.load_start.load_1m, conditions.load_end?.load_1m].filter((value): value is number => value != null);
  return cores != null && loads.some(value => value > cores);
}

function Conditions({ model, summary, settings, conditions }: { model: string; summary: RefSummary; settings: RefSettings; conditions: RefConditions }) {
  return <li className="nm-item">
    <p><strong>{model}</strong>{conditions.parameter_size ? `, ${conditions.parameter_size} parameters as Ollama reports it` : ""}{conditions.quantization ? `, ${conditions.quantization}` : ""}{conditions.size ? `, ${formatBytes(conditions.size)} on disk` : ""}.</p>
    <p><Against model={model} summary={summary} /> {summary.unchanged} of its {formatCount(summary.n)} replies gave the slip back unchanged, and {summary.not_offerable} of its offers are not among the library’s offerable words.</p>
    {summary.wall_ms && <p>On the lab’s clock, from sending a call to its last byte: median {ms(summary.wall_ms.median)}, {ms(summary.wall_ms.min)} to {ms(summary.wall_ms.max)}; {summary.within_wait} of {summary.n} within Outpost’s wait.
      {summary.ollama_ms ? ` Ollama’s own count: median ${ms(summary.ollama_ms.median)}, ${summary.ollama_within_wait} of ${summary.n} within it.` : ""}</p>}
    <p className="nm-caption">{formatCount(settings.cases)} slips after {settings.warm_up} warm-up calls; temperature {settings.temperature}, seed {settings.seed}, at most {settings.num_predict} tokens, thinking off, the reply held to a JSON object with one field. Ollama {conditions.ollama_version ?? "of an unreported version"}; {loadWords(conditions.load_start)} at the start and {loadWords(conditions.load_end)} at the end.{busy(conditions) ? " The load average was above the number of cores, so these times, and how many came within the wait, are a busy computer’s." : ""} Another computer, or this one when quiet, will give other times.</p>
  </li>;
}

function Recorded() {
  const entries = Object.entries(REFERENCE.models);
  return <div className="nm-part">
    <h3>Recorded on {formatDate(REFERENCE.provenance.measured_on)}</h3>
    <p className="nm-recorded-tag">{curly(REFERENCE.provenance.machine)}; {curly(REFERENCE.provenance.how)}.</p>
    <p className="nm-caption">{curly(REFERENCE.provenance.cases)}.</p>
    <ReferenceTable entries={entries.map(([model, entry]) => ({ model, summary: entry.summary }))} caption="A prompted local model on the development slips, beside the rule (recorded)" wait={140} />
    <ul className="nm-list">{entries.map(([model, entry]) => <Conditions key={model} model={model} {...entry} />)}</ul>
    <details className="nm-details">
      <summary>The first development slips and what each said</summary>
      <TableScroll label="The first development slips, each model's offer and the rule's">
        <table className="data-table teaching-table">
          <caption>The first development slips: each model’s offer and the rule’s (“nothing” when none)</caption>
          <thead><tr><th scope="col">Slip</th><th scope="col">Meant</th><th scope="col">The rule</th>{entries.map(([model]) => <th key={model} scope="col">{model}</th>)}</tr></thead>
          <tbody>{entries[0]?.[1].first_rows.map((row, index) => <tr key={`${row.slip}-${index}`}><td>{row.slip}</td><td>{row.word}</td><td>{row.rule ?? "nothing"}</td>
            {entries.map(([model, entry]) => <td key={model}>{entry.first_rows[index]?.offer ?? "nothing"}</td>)}</tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </div>;
}

function MeasureHere() {
  const client = useQueryClient();
  const view = useQuery(referenceQuery);
  const [model, setModel] = useState<string>("");
  const connect = useMutation({ mutationFn: connectReference, onSuccess: data => { client.setQueryData(referenceQuery.queryKey, data); if (!model && data.listed?.usable[0]) setModel(data.listed.usable[0].name); } });
  const start = useMutation({ mutationFn: (chosen: string) => startReference(chosen), onSuccess: data => client.setQueryData(referenceQuery.queryKey, data) });
  const stop = useMutation({ mutationFn: stopReference, onSuccess: () => void client.invalidateQueries({ queryKey: [...narrowKey, "reference"] }) });
  const listFocus = useFocusOn(connect.data ?? connect.error);
  const startFocus = useFocusOn(start.error ?? stop.error);
  // Focus the status line once a started measurement is drawn; a poll that lands later redraws the same line, so focus stays.
  const statusFocus = useFocusOn(start.data ?? null);
  if (view.isPending) return <Loading label="Reading the reference arm" />;
  if (view.isError) return <ErrorState error={view.error} retry={() => void view.refetch()} />;
  const data = view.data;
  const running = data.running;
  const latest = Object.values(data.latest);
  const usable = data.listed?.usable ?? [];
  return <div className="nm-part">
    <h3>Measure it here</h3>
    <p>Nothing is sent to Ollama until you press one of the buttons below. The lab asks only the Ollama at {data.address} and downloads no model: only {data.models.join(" and ")} can be chosen, and only when Ollama already holds them.</p>
    {!data.local_only_attested && <p className="nm-warn">This lab was not started with <code>MODELLAB_OLLAMA_LOCAL_ONLY=1</code>, so it will not ask Ollama to answer: a local Ollama with its cloud features on could send a request off this computer. Listing the models still works.</p>}
    <div className="nm-actions">
      <Explained action="narrow.reference.connect">
        {control => <button type="button" className="button" {...control} disabled={connect.isPending} onClick={() => connect.mutate()}>{connect.isPending ? "Listing…" : "List local models"}</button>}
      </Explained>
    </div>
    {connect.error ? <Refusal ref={listFocus} error={connect.error} /> : null}
    {data.listed && <div className="nm-stack" ref={connect.data ? listFocus : undefined} tabIndex={-1} aria-label="The local models">
      <p>Ollama {data.listed.version ?? ""} holds {data.listed.installed.length === 0 ? "no model" : data.listed.installed.join(", ")}.{usable.length === 0 ? ` Neither ${data.models.join(" nor ")} is among them; the lab does not download models.` : ""}</p>
      {usable.length > 0 && <fieldset className="nm-fields">
        <legend>Model to ask</legend>
        {usable.map(entry => <Explained key={entry.name} id="narrow.reference.model">
          {control => <label className="nm-check"><input type="radio" name="nm-reference-model" {...control} value={entry.name} checked={model === entry.name} onChange={() => setModel(entry.name)} />
            <span>{entry.name}{entry.parameter_size ? ` (${entry.parameter_size})` : ""}</span></label>}
        </Explained>)}
      </fieldset>}
    </div>}
    <div className="nm-actions">
      <Explained action="narrow.reference.start">
        {control => <button type="button" className="button button--primary" {...control} disabled={!model || !usable.some(entry => entry.name === model) || start.isPending || !!running}
          onClick={() => start.mutate(model)}>{start.isPending ? "Starting…" : `Ask it to correct the ${formatCount(data.cases)} development slips`}</button>}
      </Explained>
      {running && <Explained action="narrow.reference.stop">
        {control => <button type="button" className="button" {...control} disabled={stop.isPending} onClick={() => stop.mutate()}>Stop</button>}
      </Explained>}
    </div>
    {(start.error || stop.error) ? <Refusal ref={startFocus} error={start.error ?? stop.error} /> : null}
    {(running || latest.length > 0) && <Status ref={statusFocus}>
      {running ? <><span>Asking {running.model}: {formatCount(running.done)} of {formatCount(running.of)} slips answered.</span><progress max={running.of} value={running.done} aria-label="Slips answered" /></>
        : <span>Not asking now. {latest.map(entry => `${entry.model}: ${entry.state}, ${formatCount(entry.done)} of ${formatCount(entry.of)} slips`).join("; ")}.</span>}
    </Status>}
    {latest.map(entry => <MeasurementView key={entry.model} entry={entry} wait={data.outpost_wait_ms} />)}
    {!running && latest.length === 0 && <p className="nm-caption">No measurement here yet. A measurement is kept until the lab stops; it is not saved.</p>}
  </div>;
}

function MeasurementView({ entry, wait }: { entry: RefMeasurement; wait: number }) {
  return <div className="nm-stack">
    <h4>{entry.model}, measured here {entry.ended ? formatDate(entry.ended) : ""}</h4>
    {entry.error && <RecordError error={entry.error} />}
    {entry.summary ? <>
      <ReferenceTable entries={[{ model: entry.model, summary: entry.summary }]} caption={`${entry.model} on the development slips, measured here`} wait={wait} />
      <ul className="nm-list"><Conditions model={entry.model} summary={entry.summary} settings={entry.settings} conditions={entry.conditions} /></ul>
      <p className="nm-caption">Kept until the lab stops; not saved.</p>
    </> : <p className="nm-caption">No slip was answered.</p>}
  </div>;
}

export function ReferenceSection() {
  return <div className="nm-stack">
    <p>The rule, the counted corrector and the GPT are each small enough to answer inside Outpost’s wait. A general chat model is not trained for this job at all; asked plainly, how often does it correct a slip, and how long does it take? Here a Qwen3 model in the Ollama on this computer is asked, with one fixed prompt, to give the word each development slip was meant to be. It is not given the library’s word list, so it may offer a word the library does not hold.</p>
    <p className="nm-warn">{NOT_COMPARABLE} It is a reference, not a candidate: nothing here is for Outpost’s box. Outpost’s box waits 140 ms after typing stops before it asks (as recorded on 25 December 2026), and each time below is set against that wait.</p>
    <Recorded />
    <details className="nm-details">
      <summary>The prompt, fixed before any call</summary>
      <p className="nm-quote">{REFERENCE.prompt.text}</p>
      <p className="nm-caption">SHA-256 {REFERENCE.prompt.sha256}. The typed slip is sent alone as the person’s message. The prompt was written once and not changed after any reply was read, so the development slips were not used to choose it.</p>
    </details>
    <MeasureHere />
    <p className="nm-caption">The rule is the <GlossaryTerm term="Baseline">baseline</GlossaryTerm> here too: a model that cleared it on these slips would still not have been read on the authored test.</p>
  </div>;
}
