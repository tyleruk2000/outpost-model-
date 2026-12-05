import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { DataText, Facts, stateLabel } from "./Display";
import { ExchangeEvidence, type Stage } from "./ExchangeEvidence";
import { FinalAnswer, SourceList } from "./FinalAnswer";
import { IsolationReadings } from "./RecorderSetup";
import { sessionPath, useDetail, useResult } from "./queries";
import type { Detail, Exchange, RecorderStatus } from "./types";

const stages: [Stage, string][] = [["question", "Question"], ["passages", "Supplied passages"],
  ["messages", "Messages and tools"], ["rounds", "Ollama exchanges"], ["answer", "Outpost answer"]];

/** Compare generation with generation in manifest order. Discovery has its own evidence and is never counted as a model round. */
function protocolHistory(capture: Detail["capture"], selectedTurn: string) {
  const notes = new Map<string, string[]>();
  const turnNumbers = new Map(capture.turns.map((turn, i) => [turn.id, i + 1]));
  let probe: Exchange | undefined;
  let previous: Exchange | undefined;
  for (const exchange of capture.exchanges) {
    if (exchange.phase === "setup") {
      if (exchange.method === "GET" && exchange.path === "/api/version") probe = exchange;
      continue;
    }
    if (!exchange.turn_id || exchange.method !== "POST") continue;
    if (exchange.turn_id === selectedTurn) {
      const evidence: string[] = [];
      if (probe && exchange.protocol === "compatibility") {
        const status = probe.status === null ? "HTTP status unavailable" : `HTTP ${probe.status}`;
        evidence.push(`Native discovery (GET /api/version, ${status}) preceded this compatibility generation request. The reason for this protocol choice is unconfirmed.`);
      }
      if (previous?.turn_id && previous.protocol !== exchange.protocol) {
        evidence.push(previous.turn_id === exchange.turn_id
          ? `Generation protocol changed from ${previous.protocol} to ${exchange.protocol} within this turn.`
          : `Generation protocol changed from ${previous.protocol} in turn ${turnNumbers.get(previous.turn_id) ?? previous.turn_id} to ${exchange.protocol} in turn ${turnNumbers.get(selectedTurn) ?? selectedTurn}.`);
      }
      if (evidence.length) notes.set(exchange.id, evidence);
    }
    previous = exchange;
    probe = undefined;
  }
  return notes;
}

function Inspector({ detail, live }: { detail: Detail; live: boolean }) {
  const [params, setParams] = useSearchParams();
  const { capture, session } = detail;
  const turnId = params.get("turn") ?? capture.active_turn_id ?? capture.turns.at(-1)?.id ?? "";
  const setup = turnId === "setup" && !capture.turns.some(item => item.id === turnId) || !turnId;
  const turn = capture.turns.find(item => item.id === turnId);
  const binding = session.turns[turnId];
  const selectedStage = params.get("stage");
  const stage = setup ? "rounds" : stages.find(([key]) => key === selectedStage)?.[0] ?? "question";
  const exchanges = capture.exchanges.filter(x => setup ? x.phase === "setup" : x.phase === "turn" && x.turn_id === turnId);
  const eid = params.get("exchange");
  const x = eid ? exchanges.find(e => e.id === eid) : exchanges[stage === "answer" ? exchanges.length - 1 : 0];
  const indexed = !!turn && !!session.confirmed_turn_ids?.includes(turn.id);
  const result = useResult(capture.id, turnId, indexed, live);
  const answer = result.data?.message ? result.data : turn?.outpost_result?.message ? turn.outpost_result : result.data ?? turn?.outpost_result;
  const change = (values: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    next.set("session", capture.id);
    for (const [key, value] of Object.entries(values)) { if (value == null) next.delete(key); else next.set(key, value); }
    setParams(next);
  };
  const pick = (e: Exchange) => change({ exchange: e.id, stage });
  const protocolNotes = protocolHistory(capture, turnId);
  const assistantId = answer?.assistant_id ?? binding?.assistant_id;
  return <>
    <section className="rec-section"><h2>Capture identity</h2>
      <Facts rows={[["Session", capture.id], ["Recorded model", capture.metadata.model], ["Model digest", capture.metadata.model_digest],
        ["Installed model bytes", capture.metadata.model_bytes], ["Ollama version", capture.metadata.ollama_version],
        ["Outpost source revision", capture.metadata.source_revision], ["Created", capture.created_at]]} />
      <details><summary>Images, settings and document import records</summary><DataText value={capture.metadata} /><DataText value={session.documents} />
        <Facts rows={[["Source archive SHA-256", session.source_archive_sha256]]} /></details>
      <IsolationReadings evidence={session.last_isolation} historic />
    </section>
    <section className="rec-section"><h2>Inspect the journey</h2>
      <Explained id="recorder.captures.turn">
        {control => <label className="rec-field">Recorded turn<select {...control} value={setup ? "setup" : turnId}
          onChange={e => change({ turn: e.target.value, exchange: null, stage: null })}>
          <option value="setup">Setup and discovery</option>{capture.turns.map((t, i) => <option key={t.id} value={t.id}>Turn {i + 1} · {t.question.slice(0, 75)} · {stateLabel(t.state)}</option>)}
        </select></label>}
      </Explained>
      {setup ? <p>Discovery checks and the one-word setup request belong to setup. They can appear before or between questions.</p>
        : turn ? <>
          <p><strong>Capture outcome · {stateLabel(turn.state)}</strong></p>
          {["partial", "interrupted", "cancelled", "recording", "failed"].includes(turn.state) && <p>This turn is {turn.state}. Some model or final-answer evidence may be incomplete.</p>}
          {binding?.error && <p role="alert">{binding.error}</p>}{turn.result_error && <p role="alert">{turn.result_error}</p>}
          <p>Follow the submitted question through the captured passages, instructions and model exchanges. The Outpost answer is saved separately from the model response.</p>
          <nav className="rec-stages" aria-label="Evidence stages">{stages.map(([value, label], i) => <button key={value} data-no-explain="view" aria-current={stage === value ? "step" : undefined}
            onClick={() => change({ stage: value, exchange: null })}>{i + 1}. {label}</button>)}</nav>
        </> : <p>The selected turn is unavailable in this capture.</p>}
    </section>
    {turn && stage === "question" && <section className="rec-section"><h3>Question submitted to the recorder</h3><DataText value={turn.question} />
      <p>{assistantId ? "The host identified Outpost’s saved assistant reply for this question." : "Delivery to Outpost is unconfirmed in the available record. The recorder saves the question before attempting to send it."}</p>
      <Facts rows={[["Library search requested", binding?.use_library], ["Conversation ID", answer?.conversation_id ?? binding?.conversation_id], ["Assistant reply ID", assistantId],
        ["Started", turn.started_at], ["Finished", turn.finished_at], ["Recorded generation exchanges", exchanges.length]]} /></section>}
    {(turn || setup) && stage !== "question" && <>
      <section className="rec-section"><h3>{setup ? "Setup timeline" : "Model exchange timeline"}</h3>
        {exchanges.length > 0 ? <ol className="rec-timeline">{exchanges.map((e, i) => <li key={e.id}><button className="button button--small" data-no-explain="selection" aria-pressed={x?.id === e.id}
          onClick={() => pick(e)}>Exchange {i + 1} · {e.method} {e.path}</button><span>{e.created_at} · {e.protocol} · {e.state}</span>
          {protocolNotes.get(e.id)?.map(note => <p key={note}>{note}</p>)}</li>)}</ol>
          : <p>{setup ? "No setup exchanges were recorded." : "Zero recorded generation exchanges for this turn. A saved Outpost outcome can still be available."}</p>}
        {eid && !x && exchanges.length > 0 && <p>The selected exchange is unavailable. Choose a recorded exchange from this timeline.</p>}
      </section>
      {x && <ExchangeEvidence key={x.id} sid={capture.id} x={x} stage={stage} sourceRevision={capture.metadata.source_revision} />}
      {indexed && (stage === "answer" || stage === "passages") && result.isLoading && <Loading label="Loading confirmed Outpost answer" />}
      {indexed && result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
      {stage === "answer" && <FinalAnswer result={answer} observation={result.data} count={exchanges.length} />}
      {(stage === "passages" || stage === "answer") && <SourceList message={answer?.message} />}
    </>}
  </>;
}

/** Follows the export address exactly as a link opening in a new tab would; the server sends the ZIP as a download. */
function exportCapture(sid: string) {
  const link = document.createElement("a");
  link.href = sessionPath(sid) + "/export";
  link.target = "_blank";
  link.rel = "noreferrer";
  link.click();
}

function CaptureActions({ sid, allowed, onDeleted }: { sid: string; allowed: boolean; onDeleted: (pending: boolean) => void }) {
  const [confirm, setConfirm] = useState(false);
  const opener = useRef<HTMLButtonElement>(null);
  const title = useRef<HTMLHeadingElement>(null);
  const remove = useMutation({ networkMode: "always", retry: false, mutationFn: () => api.delete<{ deleted: boolean; cleanup_pending: boolean }>(sessionPath(sid)),
    onSuccess: answer => onDeleted(answer.cleanup_pending) });
  useEffect(() => { if (confirm) title.current?.focus(); }, [confirm]);
  const keep = () => { setConfirm(false); opener.current?.focus(); };
  return <section className="rec-section"><h3>Keep or remove this capture</h3>
    <p>The record can hold private questions, document passages, history, tool results and replies. Export contains the exact available body files, the manifest and saved Outpost observations.</p>
    {allowed ? <div className="rec-actions"><Explained action="recorder.captures.export">
      {control => <button type="button" className="button" {...control}
        onClick={() => exportCapture(sid)}>Export exact capture</button>}
    </Explained>
      <button ref={opener} className="button" aria-expanded={confirm} onClick={() => setConfirm(true)}>Delete capture</button></div>
      : <p>Stop this instance and let all recorder operations and exchanges settle before exporting or deleting it.</p>}
    {confirm && allowed && <div className="rec-experiment" onKeyDown={e => { if (e.key === "Escape" && !remove.isPending) keep(); }}>
      <h4 ref={title} tabIndex={-1}>Delete this saved capture?</h4><p>Deletion removes the saved evidence for session {sid}. Source files, model weights and earlier exports stay where they are.</p>
      <div className="rec-actions"><Explained action="recorder.captures.delete">
        {control => <button className="button" {...control} disabled={remove.isPending} onClick={() => remove.mutate()}>Confirm deletion</button>}
      </Explained>
        <button className="button" data-no-explain="disclosure" disabled={remove.isPending} onClick={keep}>Keep capture</button></div></div>}
    {remove.isError && <ErrorState error={remove.error} />}
  </section>;
}

export function CaptureDetail({ status }: { status: RecorderStatus }) {
  const [params, setParams] = useSearchParams();
  const historyHeading = useRef<HTMLHeadingElement>(null);
  const [notice, setNotice] = useState("");
  const history = [...status.history].sort((a, b) => b.created_at.localeCompare(a.created_at));
  const selection = params.get("session") ?? history[0]?.id ?? "";
  const invalid = !!selection && !/^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/.test(selection);
  const sid = invalid ? "" : selection;
  const busy = status.operation?.state === "running";
  const live = !!sid && status.runtime.session_id === sid;
  const query = useDetail(sid, busy && live);
  const client = useQueryClient();
  const data = query.data;
  const clear = (pending: boolean) => {
    client.setQueryData<RecorderStatus>(["recorder", "status"], old => old && { ...old, history: old.history.filter(item => item.id !== sid) });
    setParams({ view: "captures" }, { replace: true });
    setNotice(pending ? "Capture removed from history. File cleanup is pending." : "Capture deleted.");
    historyHeading.current?.focus();
    void client.invalidateQueries({ queryKey: ["recorder", "status"] });
    client.removeQueries({ queryKey: ["recorder", "session", sid] });
  };
  return <>
    <section className="rec-section"><h2 ref={historyHeading} tabIndex={-1}>Saved captures</h2>
      {notice && <p role="status">{notice}</p>}
      {invalid && <p role="alert">Invalid capture identifier.</p>}
      {history.length ? <Explained id="recorder.captures.capture">
        {control => <label className="rec-field">Capture<select {...control} value={sid} onChange={e => setParams({ session: e.target.value })}>
          {history.map(s => <option key={s.id} value={s.id}>{s.created_at} · {s.metadata.model} · {s.id}</option>)}
        </select></label>}
      </Explained> : <Empty title="No saved captures yet" hint={<>Choose <Link to="/recorder">Set up</Link> to start an isolated session and record its exchanges.</>} />}
    </section>
    {!!sid && query.isLoading && <Loading label="Loading the capture" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {data && <><Inspector key={sid} detail={data} live={live && busy} />
      <CaptureActions key={`actions-${sid}`} sid={sid} allowed={!busy && !live && status.runtime.state !== "cleanup_required" && !data.capture.active_turn_id
        && !data.capture.turns.some(t => t.state === "recording") && !data.capture.exchanges.some(e => e.state === "recording")} onDeleted={clear} /></>}
  </>;
}
