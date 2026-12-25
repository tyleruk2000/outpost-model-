import { useMutation } from "@tanstack/react-query";
import { useLimits } from "../../api/limits";
import { describedBy } from "../../components/GenerationSettings";
import { fitsTextLimit, TextLimitNote } from "../../components/TextLimitNote";
import { useId, useState, type Ref } from "react";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { formatBytes } from "../../components/format";
import { knowledge } from "./api";
import { ModelPicker } from "./ModelPicker";
import { RetrievalEvidence } from "./RetrievalEvidence";
import { Developer, guide, retrievalTitle, short } from "./Teaching";
import type { JobStatus, Level, PinnedEncoder, Retrieval as SearchMethod, SearchReceipt, Snapshot } from "./types";
import { shortId } from "../../components/recordNames";

export type SearchSetup = { question: string; retrieval: SearchMethod | null; topK: string; encoderPrivate: boolean };
type Props = { initialEncoder?: { run_id: string; step: number } | undefined; snapshot?: Snapshot | undefined; evidenceSnapshot?: Snapshot | undefined; search?: SearchReceipt | undefined; setup: SearchSetup; level: Level;
  chosen: string[]; inspected: string; current: boolean; busy: boolean; waiting: boolean;
  passageHeading?: Ref<HTMLHeadingElement>;
  onSetup: (setup: SearchSetup) => void; onJob: (job: JobStatus) => void;
  onChoose: (ids: string[]) => void; onInspect: (id: string) => void; onInput: () => void };

function LocalMiniLM() {
  const setup = useMutation({ mutationFn: knowledge.minilmSetup });
  return <div className="kb-stack">
    <p className="section__note">MiniLM uses verified local pretrained weights. It splits text into WordPiece tokens, reads groups of up to 256 positions and returns 384 numbers per question or passage.</p>
    <div className="kb-actions">
      <Explained action="knowledge.search.minilm_check">
        {control => <button {...control} type="button" className="button button--small" disabled={setup.isPending} onClick={() => setup.mutate()}>Check local MiniLM setup</button>}
      </Explained>
      <Link to={guide + "#set-up-local-minilm"}>Set up MiniLM in a terminal</Link>
    </div>
    {setup.isPending && <Loading label="Checking local setup" />}
    {setup.isError && <ErrorState error={setup.error} />}
    {setup.data && <div className="kb-budget kb-stack" role="status">
      <p>{setup.data.runtime_present ? "Local environment found" : "Local environment missing"}
        {" · "}{setup.data.asset_directory_present ? "Asset directory found" : "Asset directory missing"}</p>
      <p><code>{setup.data.repository}</code> · <code>{setup.data.revision}</code> · {setup.data.licence}
        {" · "}{formatBytes(setup.data.total_bytes)} ({setup.data.total_bytes.toLocaleString("en-GB")} bytes)</p>
      <p className="section__note">Download the files deliberately from the pinned source. Import them into <code>{setup.data.default_destination}</code>.
        {" "}The local search verifies the files when you run it.</p>
      <a href={setup.data.source_url} target="_blank" rel="noreferrer">Pinned files and model card</a>
    </div>}
  </div>;
}

export function Retrieval({ initialEncoder, snapshot, evidenceSnapshot, search, setup, level, chosen, inspected, passageHeading, current, busy, waiting, onSetup, onJob,
  onChoose, onInspect, onInput }: Props) {
  const [method, setMethod] = useState(setup.retrieval?.kind ?? (initialEncoder ? "scratch_encoder" : "bm25"));
  const [consent, setConsent] = useState(false);
  const [consentKey, setConsentKey] = useState("");
  const submit = useMutation({ mutationFn: knowledge.search, onSuccess: onJob });
  const key = `${snapshot?.id ?? ""}/${setup.retrieval?.kind === "scratch_encoder" ? setup.retrieval.expected_revision : (setup.retrieval?.kind ?? method)}`;
  const confirmed = consent && consentKey === key;
  const needsConsent = snapshot?.private || setup.encoderPrivate;
  const topK = Number(setup.topK);
  // The route counts the question's characters and UTF-8 bytes (`GET /api/limits`), so the page counts the same.
  const limits = useLimits();
  const questionLimit = limits.data?.text.knowledge_question;
  const questionCount = useId();
  const canSearch = snapshot && setup.retrieval && setup.question.trim().length > 0 && !!questionLimit && fitsTextLimit(setup.question, questionLimit) &&
    Number.isInteger(topK) && topK >= 1 && topK <= 10 && (!needsConsent || confirmed);
  const request = snapshot && setup.retrieval ? { snapshot_id: snapshot.id, question: setup.question,
    retrieval: setup.retrieval, top_k: topK, confirm_private: confirmed } : undefined;

  return <div className="kb-stack">
    <section className="kb-panel">
      <h2>Find passages</h2>
      {snapshot ? <p><strong>{snapshot.dataset.name}</strong> · Snapshot <code>{short(snapshot.id)}</code></p> :
        <Empty title="Choose a saved snapshot first" hint="Prepare documents or open an existing snapshot from saved evidence." />}
      <form className="kb-stack" onSubmit={event => { event.preventDefault(); if (request && canSearch && !busy) submit.mutate(request); }}>
        <Explained id="knowledge.search.question">
          {control => <><label>Question<textarea {...control} rows={3} value={setup.question} disabled={busy || submit.isPending}
            aria-invalid={!!questionLimit && !fitsTextLimit(setup.question, questionLimit) || undefined}
            aria-describedby={describedBy(control, questionLimit && questionCount)}
            onChange={event => onSetup({ ...setup, question: event.target.value })} /></label>
            {questionLimit && <TextLimitNote id={questionCount} text={setup.question} limit={questionLimit} />}
            {limits.isPending && <Loading label="Reading the server's limit on the question" />}
            {limits.isError && <ErrorState error={limits.error} retry={() => void limits.refetch()} />}</>}
        </Explained>
        <div className="kb-fields">
          <Explained id="knowledge.search.method">
            {control => <label>Search method<select {...control} value={method} disabled={busy || submit.isPending} onChange={event => {
              const next = event.target.value as SearchMethod["kind"];
              setMethod(next); setConsent(false);
              onSetup({ ...setup, retrieval: next === "scratch_encoder" ? null : { kind: next }, encoderPrivate: false });
            }}>{Object.entries(retrievalTitle).map(([kind, title]) => <option key={kind} value={kind}>{title}</option>)}</select></label>}
          </Explained>
          <Explained id="knowledge.search.top_k">
            {control => <label>Top passages<input {...control} type="number" min={1} max={10} value={setup.topK} disabled={busy || submit.isPending}
              onChange={event => onSetup({ ...setup, topK: event.target.value })} /></label>}
          </Explained>
        </div>
        {method === "bm25" && <p className="section__note">Word search ranks passages by shared words and how rare those words are. Try it for names or exact terms. It can miss the same idea expressed in different words.</p>}
        {method === "scratch_encoder" && <>
          <p className="section__note">The saved embedding model compares a list of numbers for the question with one for each passage. It uses the first 64 characters of each. For longer notes, try “Use short passages for small models” in Prepare documents.</p>
          <ModelPicker purpose="search" disabled={busy || submit.isPending}
            initial={setup.retrieval?.kind === "scratch_encoder" ? setup.retrieval : initialEncoder}
            onChange={() => onSetup({ ...setup, retrieval: null, encoderPrivate: false })}
            onPinned={(encoder: PinnedEncoder) => onSetup({ ...setup, retrieval: { kind: "scratch_encoder", run_id: encoder.run_id,
              step: encoder.step, expected_revision: encoder.revision }, encoderPrivate: encoder.private })} />
          {setup.retrieval?.kind === "scratch_encoder" && <p role="status">Pinned search encoder · Saved step {setup.retrieval.step} · Revision <code>{shortId(setup.retrieval.expected_revision, "revision")}</code></p>}
        </>}
        {method === "base_minilm" && <LocalMiniLM />}
        <p className="section__note">Top passages sets how many ranked results the lab chooses initially. You can change that selection after searching.</p>
        {needsConsent && <Explained id="knowledge.search.consent">
          {control => <label className="kb-check"><input {...control} type="checkbox" checked={confirmed}
            disabled={busy || submit.isPending} onChange={event => { setConsent(event.target.checked); setConsentKey(key); }} />
            I agree to use the private material in this local search.
          </label>}
        </Explained>}
        <div className="kb-actions"><Explained action="knowledge.search.find">
          {control => <button {...control} className="button button--primary" disabled={!canSearch || busy || submit.isPending}>Find passages</button>}
        </Explained>
          {current && <button type="button" className="button" data-no-explain="navigation" onClick={onInput}>Build model input</button>}</div>
      </form>
      {submit.isPending && <Loading label="Starting search" />}
      {submit.isError && <ErrorState error={submit.error} />}
      {level === "Developer" && request && <Developer label="Search request (POST /api/knowledge/search)" value={request} />}
    </section>
    {waiting && <Loading label="Loading saved search results" />}
    {search && <>
      {!current && <p className="note" role="status">This search is from an earlier setup. Its saved question and ranks stay here. Run a new search to use your edited setup.</p>}
      <RetrievalEvidence key={search.id} search={search} snapshot={evidenceSnapshot} level={level}
        chosen={chosen} inspected={inspected} passageHeading={passageHeading} onInspect={onInspect} onChoose={current ? onChoose : undefined} disabled={busy} />
    </>}
  </div>;
}
