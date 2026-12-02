import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { knowledge } from "./api";
import { ModelPicker } from "./ModelPicker";
import { RetrievalEvidence } from "./RetrievalEvidence";
import { Developer, short } from "./Teaching";
import type { JobStatus, Level, PinnedEncoder, Retrieval as SearchMethod, SearchReceipt, Snapshot } from "./types";

export type SearchSetup = { question: string; retrieval: SearchMethod | null; topK: string; encoderPrivate: boolean };
type Props = { snapshot?: Snapshot | undefined; evidenceSnapshot?: Snapshot | undefined; search?: SearchReceipt | undefined; setup: SearchSetup; level: Level;
  chosen: string[]; inspected: string; current: boolean; busy: boolean; waiting: boolean;
  onSetup: (setup: SearchSetup) => void; onJob: (job: JobStatus) => void;
  onChoose: (ids: string[]) => void; onInspect: (id: string) => void; onInput: () => void };

export function Retrieval({ snapshot, evidenceSnapshot, search, setup, level, chosen, inspected, current, busy, waiting, onSetup, onJob,
  onChoose, onInspect, onInput }: Props) {
  const [method, setMethod] = useState(setup.retrieval?.kind ?? "bm25");
  const [consent, setConsent] = useState(false);
  const [consentKey, setConsentKey] = useState("");
  const submit = useMutation({ mutationFn: knowledge.search, onSuccess: onJob });
  const key = `${snapshot?.id ?? ""}/${setup.retrieval?.kind === "scratch_encoder" ? setup.retrieval.expected_revision : "words"}`;
  const confirmed = consent && consentKey === key;
  const needsConsent = snapshot?.private || setup.encoderPrivate;
  const topK = Number(setup.topK);
  const canSearch = snapshot && setup.retrieval && setup.question.trim().length > 0 && Array.from(setup.question).length <= 2048 &&
    Number.isInteger(topK) && topK >= 1 && topK <= 10 && (!needsConsent || confirmed);
  const request = snapshot && setup.retrieval ? { snapshot_id: snapshot.id, question: setup.question,
    retrieval: setup.retrieval, top_k: topK, confirm_private: confirmed } : undefined;

  return <div className="kb-stack">
    <section className="kb-panel">
      <h2>Find passages</h2>
      {snapshot ? <p><strong>{snapshot.dataset.name}</strong> · Snapshot <code>{short(snapshot.id)}</code></p> :
        <Empty title="Choose a saved snapshot first" hint="Prepare documents or open an existing snapshot from saved evidence." />}
      <form className="kb-stack" onSubmit={event => { event.preventDefault(); if (request && canSearch && !busy) submit.mutate(request); }}>
        <label>Question<textarea rows={3} value={setup.question} disabled={busy || submit.isPending}
          onChange={event => onSetup({ ...setup, question: event.target.value })} /></label>
        <div className="kb-fields">
          <label>Search method<select value={method} disabled={busy || submit.isPending} onChange={event => {
            const next = event.target.value === "bm25" ? "bm25" : "scratch_encoder";
            setMethod(next); setConsent(false);
            onSetup({ ...setup, retrieval: next === "bm25" ? { kind: "bm25" } : null, encoderPrivate: false });
          }}><option value="bm25">Word search (BM25)</option><option value="scratch_encoder">Saved scratch encoder</option></select></label>
          <label>Top passages<input type="number" min={1} max={10} value={setup.topK} disabled={busy || submit.isPending}
            onChange={event => onSetup({ ...setup, topK: event.target.value })} /></label>
        </div>
        {method === "scratch_encoder" && <>
          <p className="section__note">The encoder uses at most 64 characters from each question or passage. Try the short preset if your chunks are much longer.</p>
          <ModelPicker purpose="search" disabled={busy || submit.isPending}
            initial={setup.retrieval?.kind === "scratch_encoder" ? setup.retrieval : undefined}
            onChange={() => onSetup({ ...setup, retrieval: null, encoderPrivate: false })}
            onPinned={(encoder: PinnedEncoder) => onSetup({ ...setup, retrieval: { kind: "scratch_encoder", run_id: encoder.run_id,
              step: encoder.step, expected_revision: encoder.revision }, encoderPrivate: encoder.private })} />
          {setup.retrieval?.kind === "scratch_encoder" && <p role="status">Pinned search encoder · Saved step {setup.retrieval.step} · Revision <code>{short(setup.retrieval.expected_revision)}</code></p>}
        </>}
        {needsConsent && <label className="kb-check"><input type="checkbox" checked={confirmed}
          disabled={busy || submit.isPending} onChange={event => { setConsent(event.target.checked); setConsentKey(key); }} />
          I agree to use the private material in this local search.
        </label>}
        <div className="kb-actions"><button className="button button--primary" disabled={!canSearch || busy || submit.isPending}>Find passages</button>
          {current && <button type="button" className="button" onClick={onInput}>Build model input</button>}</div>
      </form>
      {submit.isPending && <Loading label="Starting search" />}
      {submit.isError && <ErrorState error={submit.error} />}
      {level === "Developer" && request && <Developer label="Search request (POST /api/knowledge/search)" value={request} />}
    </section>
    {waiting && <Loading label="Loading saved search results" />}
    {search && <>
      {!current && <p className="note" role="status">This search is from an earlier setup. Its saved question and ranks stay here. Run a new search to use your edited setup.</p>}
      <RetrievalEvidence key={search.id} search={search} snapshot={evidenceSnapshot} level={level}
        chosen={chosen} inspected={inspected} onInspect={onInspect} onChoose={current ? onChoose : undefined} disabled={busy} />
    </>}
  </div>;
}
