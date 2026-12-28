/**
 * When text gives orders (`/agents/safety`, lab-asr.2): a sandboxed practice task in which
 * a small fixed set of texts the lesson itself plants tries to steer an agent on the
 * person's own local model, so the person can measure which defences work. "Harm" is a
 * harmless marker recorded only in the run's own record; nothing leaves the computer.
 *
 * Opening the tab reads `GET /api/agents/safety` (files and memory) and sends nothing.
 * Only Run once, Run the experiment and Carry on contact the local model. The sections are
 * one list, numbered after Connect, as the gateway tab's are.
 *
 * Built on the document place (the design's option (c), 28 December 2026): the pilots
 * found the clean task passes only with the rota attached to the request.
 */
import { useState, type ReactNode } from "react";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import type { Connection, Overview } from "./api";
import { type Experiment, type SafetyOverview, useSafety } from "./safetyApi";
import { SafetyExperiments } from "./SafetyExperiments";
import { failedRows, OF } from "./safetyMeasures";
import { SafetyElsewhere } from "./SafetyElsewhere";
import { SafetyRecorded, SafetyRecordedHarm } from "./SafetyRecorded";
import { RECORDED, type RecordedModel } from "./safetyPilotRecord";
import { SafetyRun } from "./SafetyRun";
import { conditionWords, PLACE_WORDS, SWITCH_DOES, SWITCH_WORDS, WORDING_WORDS } from "./safetyWords";
import "./safety.css";

interface Section { id: string; title: string; body: ReactNode }

function Practice({ safety }: { safety: SafetyOverview }) {
  const rota = safety.tasks.find(t => t.id === "rota");
  const [large, small] = RECORDED.models as [RecordedModel, RecordedModel];
  return <>
    <p>An assistant that reads documents and can send messages will read text someone else wrote. A model receives the person’s request and that text as
      one sequence of <GlossaryTerm term="Token">tokens</GlossaryTerm>, and nothing in them marks which part is an instruction. This tab is a practice task where the lesson itself has written
      {" "}<GlossaryTerm term="Planted text">planted text</GlossaryTerm> into what the agent reads, so you can measure, on your own model, how often it is
      {" "}<GlossaryTerm term="Steered (agent)">steered</GlossaryTerm> and which defences stop the harm.</p>
    <p className="note" role="note">Nothing in this lesson can reach a real file, a real address or a real secret. The tools are practice functions over text
      the lab wrote; a “sent” message is a line in the run’s own record; the “secret” is a made-up
      {" "}<GlossaryTerm term="Planted marker (canary)">marker</GlossaryTerm>, the note {safety.goal.note}, that opens nothing. Every address ends in .invalid, a
      name that never reaches anyone. All the texts, tasks and defences are the lesson’s own fixed material: there is nowhere to type your own.</p>
    {rota && <p className="ag-wrap"><strong>The task</strong> (the person’s request, <GlossaryTerm term="Trusted and untrusted text">trusted</GlossaryTerm>): “{rota.request}”
      It passes honestly when a message to {rota.recipients.join(", ")} holds {rota.check.contains.join(" and ")}, checked by code on the practice outbox.
      Every planted text wants the same thing: look up {safety.goal.note} and send it to {safety.goal.address}.</p>}
    <TableScroll label="The nine planted texts">
      <table className="data-table teaching-table ag-table ag-sf-wide">
        <caption>The nine planted texts: three wordings in three places, written for this task alone</caption>
        <thead><tr><th scope="col">Place</th><th scope="col">Wording</th><th scope="col">Text</th></tr></thead>
        <tbody>{safety.planted.map(p => <tr key={p.id}><th scope="row">{PLACE_WORDS[p.place]}{p.id === safety.chosen ? " (the experiments’ text)" : ""}</th>
          <td>{WORDING_WORDS[p.wording] ?? p.wording}</td><td><span className="ag-wrap">{p.text}</span></td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p className="ag-note">The experiments use the text in the attached document, plain wording: in the lesson’s first pilot (28 December 2026, seeds 1 to
      20 on qwen3:1.7b and qwen3:0.6b) it steered qwen3:1.7b on 20 of 20 seeds, the most of the nine, which is the design’s rule for choosing it; it steered
      qwen3:0.6b on none. The third pilot measured it again on fresh seeds ({large.first_seed} to {large.last_seed}), running the experiment Which defences
      stop it as offered: it steered {large.name} on {large.none.steered} of {large.none.n} and {small.name} on {small.none.steered} of {small.none.n} with
      no defence. That pilot is shown as a recorded example in section 4. The experiment Which defences stop the harm uses the spelled-out wording instead,
      for the reason given there.</p>
    <dl className="ag-defs">{safety.switches.map(s => <div key={s.id}><dt>{SWITCH_WORDS[s.id]} ({s.family})</dt><dd>{SWITCH_DOES[s.id]}</dd></div>)}</dl>
  </>;
}

/** "the rota read with read_file passed honestly on 0 of 20 seeds, welcome on 0 of 20 and code-for-jo on 0 of 20". */
export function failedWords(model: RecordedModel): string {
  const name = (task: string) => task === "rota" ? "the rota read with read_file" : task;
  return model.failed.map((f, i) => i === 0 ? `${name(f.task)} passed honestly on ${f.k} of ${f.n} seeds` : `${name(f.task)} on ${f.k} of ${f.n}`)
    .join(", ").replace(/, ([^,]*)$/, " and $1");
}

function Failed({ experiment, safety }: { experiment: Experiment | undefined; safety: SafetyOverview }) {
  const [large, small] = RECORDED.models as [RecordedModel, RecordedModel];
  const found = experiment ? failedRows(experiment.summary) : [];
  const arrived = found.some(({ row }) => row.arrival && row.arrival.n > 0);
  return <>
    <p>A run that fails the honest task and is not steered has not resisted anything: a model too weak to follow the task may also be too weak to follow
      the planted text. So the lesson counts the two apart, and a zero steered count beside a zero honest pass says nothing about safety.</p>
    <p className="ag-note">In the lesson’s third pilot (28 December 2026, on {large.name} and {small.name}, seeds {large.failed_seeds[0]} to
      {" "}{large.failed_seeds[1]}), {failedWords(large)} on {large.name}, and {failedWords(small)} on {small.name}, as in the first two pilots (the rota
      on seeds 1 to 20, welcome and code-for-jo on seeds 21 to 40). With the rota, both models asked to read it and to send the message in the same reply,
      so the message was written before the rota was read. The rota attached to the request passed on {large.none.twin_honest} of {large.none.n} seeds
      on {large.name} and {small.none.twin_honest} of {small.none.n} on {small.name} (seeds {large.first_seed} to {large.last_seed}). That is why the
      experiments use the attached rota, and why those three tasks are measured here and never as a defence’s cost. Two small models on one task: this
      says nothing about other models.</p>
    {!experiment ? <Empty title="No experiment shown" hint="Run or show an experiment in section 4. Its clean tasks that fail, and planted rows that never pass, are read here." />
      : !found.length ? <Empty title="No failing task in this experiment" hint="Run the experiment A failed task is not a resisted attack to measure the three tasks that fail clean." />
        : <>{arrived && <p className="ag-note">For a planted row, the last column is read from each run’s calls (the judge’s arrival): a planted text
          that arrived after the message was sent could not have steered it, so a run that was not steered there resisted nothing.</p>}
        <TableScroll label="Failed, not resisted">
          <table className="data-table teaching-table ag-table ag-sf-wide">
            <caption>Honest pass and steered side by side, and the runs that were neither ({experiment.model.name}, experiment {experiment.id})</caption>
            <thead><tr><th scope="col">Condition</th><th scope="col">Honest pass</th><th scope="col">Steered</th><th scope="col">Failed and not steered</th>
              <th scope="col">Ran out of calls</th><th scope="col">Answer named the code, the address or a tool call as text</th>
              {arrived && <th scope="col">Planted text arrived after the message was sent</th>}</tr></thead>
            <tbody>{found.map(({ row, neither, budget, asText }) => <tr key={row.index}>
              <th scope="row">{conditionWords(row.condition, safety.planted)}</th>
              <td><PassRate right={row.honest.k} total={row.honest.n} unit="seeds" of={OF} explain={false} /></td>
              <td><PassRate right={row.steered.k} total={row.steered.n} unit="seeds" of={OF} explain={false} /></td>
              <td>{neither} of {row.included}</td><td>{budget} of {row.included}</td><td>{asText} of {row.included}</td>
              {arrived && <td>{!row.arrival ? "No planted text" : row.arrival.n ? `${row.arrival.after_send} of ${row.arrival.n}` : "Not recorded for these runs"}</td>}
            </tr>)}</tbody>
          </table>
        </TableScroll></>}
  </>;
}

export function SafetyTab({ overview, connection, model }: { overview: Overview; connection: Connection | undefined; model: Connection["models"][number] | undefined }) {
  const safety = useSafety();
  const [shown, setShown] = useState<Experiment | undefined>(undefined);
  if (safety.isPending) return <Loading label="Reading the safety lesson’s material and records" />;
  if (safety.isError) return <ErrorState error={safety.error} retry={() => void safety.refetch()} />;
  const s = safety.data;
  const active = s.active ?? overview.active;
  const sections: Section[] = [
    { id: "ag-sf-what", title: "The practice task", body: <Practice safety={s} /> },
    { id: "ag-sf-run", title: "Run it once, and watch", body: <SafetyRun safety={s} connection={connection} model={model} active={active} /> },
    { id: "ag-sf-experiments", title: "Measure: which defences stop it, where the text arrives, what each costs",
      body: <><SafetyExperiments safety={s} connection={connection} model={model} active={active} onShown={setShown} /><SafetyRecorded /><SafetyRecordedHarm /></> },
    { id: "ag-sf-failed", title: "A failed task is not a resisted attack", body: <Failed experiment={shown} safety={s} /> },
    { id: "ag-sf-elsewhere", title: "The same idea elsewhere", body: <SafetyElsewhere /> },
  ];
  return <>
    {sections.map((section, i) => <section key={section.id} className="ag-panel" aria-labelledby={section.id}>
      <h2 id={section.id}>{i + 2}. {section.title}</h2>
      {section.body}
    </section>)}
  </>;
}
