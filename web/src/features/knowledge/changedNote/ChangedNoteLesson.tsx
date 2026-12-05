import { useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../../components/ControlHelp";
import { knowledgePath } from "../api";
import { modelTitle, short } from "../Teaching";
import type { Model } from "../types";
import { EditionPanel, type Publication } from "./EditionPanel";
import { question } from "./evidence";
import { PinModel } from "./PinModel";
import { Reopen, Results } from "./Readings";
import { Trial, type Reading } from "./Trial";
import "./changedNote.css";

export function ChangedNoteLesson() {
  const [round, setRound] = useState(1);
  return <div className="kb-stack"><Experiment key={round} round={round} reset={() => setRound(round+1)} />
    <Reopen /><Link to="/knowledge">Open Knowledge history</Link></div>;
}

function Experiment({round,reset}: {round:number; reset:()=>void}) {
  const [asked, setQuestion] = useState(question);
  const [model,setModel] = useState<Model>();
  const [original,setOriginal] = useState<Publication>();
  const [revised,setRevised] = useState<Publication>();
  const [removed,setRemoved] = useState<Publication>();
  const [editing, edit] = useState(false), [draftReady, setDraftReady] = useState(false), [deleting, showRemoval] = useState(false);
  const [base,setBase] = useState<Reading>(), [stale,setStale] = useState<Reading>();
  const [fresh,setFresh] = useState<Reading>(), [deletion,setDeletion] = useState<Reading>();
  const readings = [{label:"Original index",reading:base},{label:"Stale index",reading:stale},
    {label:"Refreshed index",reading:fresh},{label:"Deletion index",reading:deletion}]
    .filter((row): row is {label:string; reading:Reading} => !!row.reading);
  const active = removed ?? revised ?? original;
  return <>
    <section className="kb-panel"><div className="kb-head"><h2>Change a note, then ask again</h2>
      <Link to="/guides/changed-note-experiment">Changed-note guide</Link></div>
      <p>Falcon’s note starts with 3 servers. Edit it to 5 and ask the same question. Which number can search find before and after you publish the edit? What does the model actually say?</p>
      <ol className="changed-note-flow" aria-label="How the note reaches a reply">
        <li><strong>Import the words</strong>
          <span>{draftReady && !revised ? "Edited dataset awaiting publication" : active ? active.snapshot.dataset.name : "Falcon.txt and Garden.txt"}</span></li>
        <li><strong>Find a passage</strong>
          <span>{active ? `Published snapshot ${short(active.snapshot.id)} · ${active.snapshot.totals.chunks} passages` : "Publish a snapshot to make its passages searchable"}</span></li>
        <li><strong>Build the input</strong>
          <span>{readings.length ? `Last completed search returned ${readings.at(-1)!.reading.search.selected_chunk_ids.length} passages` : "Add the retrieved words to the question for one answer"}</span></li>
        <li><strong>Generate the reply</strong>
          <span>{model ? `Fixed weights · ${modelTitle(model)}` : "Use the same saved model with and without passages"}</span></li>
      </ol>
      <p>This tab holds the draft and predictions. Published documents, search results and answer attempts have separate saved records in Knowledge history.</p>
      <div className="kb-head"><strong>Comparison {round}</strong>
        {(active || model) && <Explained action="knowledge.note.restart">
          {control => <button {...control} className="button button--small" onClick={reset}>Start a new comparison</button>}
        </Explained>}</div>
      <Explained id="knowledge.note.question">
        {control => <label className="kb-single-field">Question for every arm<input {...control} value={asked} disabled={!!model} maxLength={2048} onChange={e => setQuestion(e.target.value)} /></label>}
      </Explained>
      {active && <p role="status">Active snapshot <Link to={knowledgePath("snapshots",active.snapshot.id)}>{active.snapshot.id}</Link>
        {active.finishedAt && <> · publication job completed {active.finishedAt}</>}</p>}
      {model && <p>Pinned {modelTitle(model)} · <code>{model.kind === "native" ? model.expected_revision : model.digest}</code>.
        Each arm uses word search, up to two matches, temperature 0, seed 0 and eight new tokens. Native inputs must fit through generation.
        {model.kind === "ollama" && " Ollama is asked for a 4,096-token context. Its internal token window is unverified."}</p>}
    </section>
    {!original && <EditionPanel edition="original" canPublish onDraft={() => {}} onPublished={setOriginal} />}
    {original && !model && (asked.trim() ? <PinModel onPinned={setModel} /> : <p>Enter a question before pinning the model.</p>)}
    {original && model && !base && <Trial label="Original index" snapshot={original.snapshot} asked={asked} model={model} onFinish={setBase} />}
    {base && !editing && <button className="button button--primary" data-no-explain="disclosure" onClick={() => edit(true)}>Draft the edited edition</button>}
    {original && editing && !revised && <EditionPanel edition="revised" previous={original.snapshot} canPublish={!!stale}
      onDraft={() => setDraftReady(true)} onPublished={setRevised} />}
    {original && model && draftReady && !stale && <Trial label="Stale index" snapshot={original.snapshot} asked={asked} model={model} onFinish={setStale} />}
    {model && revised && !fresh && <Trial label="Refreshed index" snapshot={revised.snapshot} asked={asked} model={model} onFinish={setFresh} />}
    {fresh && !deleting && <button className="button" data-no-explain="disclosure" onClick={() => showRemoval(true)}>Try removing Falcon from a new draft</button>}
    {revised && deleting && !removed && <EditionPanel edition="removed" previous={revised.snapshot} canPublish onDraft={() => {}} onPublished={setRemoved} />}
    {model && removed && !deletion && <Trial label="Deletion index" snapshot={removed.snapshot} asked={asked} model={model} onFinish={setDeletion} />}
    {!!readings.length && <Results readings={readings} />}
  </>;
}
