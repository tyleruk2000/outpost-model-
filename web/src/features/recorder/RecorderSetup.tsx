import { useState } from "react";
import { GuideDiagram } from "../guides/GuideDiagram";
import { DataText, Facts, stateLabel } from "./Display";
import { root } from "./queries";
import type { Isolation, RecorderStatus, SubmitAction } from "./types";
import "../guides/guides.css";

const diagram = `flowchart TD
  accTitle: Inside the offline recorder
  accDescr: The lab asks an isolated Outpost. Outpost builds messages from its own library. A restricted recorder passes them to offline Ollama and saves both directions. The lab can reopen the saved evidence after stopping.
  A[Model lab] --> B[Isolated Outpost]
  L[Copied local documents] --> B
  B --> R[Session recorder]
  R --> O[Offline Ollama]
  O --> R
  R --> C[Saved exchanges]
  B --> F[Saved Outpost answer]`;

export function IsolationReadings({ evidence, historic = false }: { evidence?: Isolation | null; historic?: boolean }) {
  const blocked = (value: unknown) => value === true ? "Blocked" : value === false ? "Reachable" : "Unavailable";
  return <section className="rec-section">
    <h3>{historic ? "Saved isolation check" : "Current isolation check"}</h3>
    {evidence ? <>
      <p>Measured at <time>{evidence.checked_at}</time>. The probes ran inside each isolated network.</p>
      <div className="rec-pair">{(["outpost", "ollama"] as const).map(side => <div key={side}>
        <h4>{side === "ollama" ? "Ollama" : "Outpost"}</h4>
        <Facts rows={[
          ["Public HTTP", blocked(evidence[side]?.http_blocked)], ["Public DNS", blocked(evidence[side]?.dns_blocked)],
          ["Usable network interfaces", evidence[side]?.interfaces],
          ...(side === "outpost" ? [["Direct Ollama port", blocked(evidence[side]?.raw_ollama_blocked)]] as [string, unknown][] : []),
        ]} />
      </div>)}</div>
      <details><summary>Check data, routes and model digest</summary><DataText value={evidence} /></details>
    </> : <p>{historic ? "This capture has no saved isolation reading." : "No current reading. Start the instance, then choose Check to measure the network boundary and the selected model."}</p>}
  </section>;
}

export function RecorderSetup({ status, busy, submit }: { status: RecorderStatus; busy: boolean; submit: SubmitAction }) {
  const [model, setModel] = useState("");
  const [tools, setTools] = useState(false);
  const { runtime, setup } = status;
  const active = status.history.find(capture => capture.id === runtime.session_id);
  const missing = setup.missing_prepared_assets.map(asset => asset === "outpost" ? "Outpost" : asset);
  return <>
    <section className="rec-intro"><div><h2>Follow a question through three programs</h2>
      <p><strong>Outpost</strong> searches its copied documents and builds messages. <strong>Ollama</strong> runs the selected model. The <strong>recorder</strong> saves the requests and replies that pass between them. Model lab lets you inspect those files.</p>
      <p>This setup creates a separate Outpost library. Its private connection goes through the recorder to Ollama. Both run offline during the experiment.</p>
    </div><GuideDiagram text={diagram} /></section>
    <section className="rec-section"><h2>Set up the isolated instance</h2>
      <p>Prepare builds the Outpost and recorder helper images on the lab machine. This explicit step can download build dependencies.
        Start requires Docker, a locally installed Linux Ollama image and model weights, including the full model tag. Start never pulls a model.</p>
      {missing.length > 0 && <p>Missing prepared images: {missing.join(", ")}. Choose Prepare to build them.</p>}
      <Facts rows={[["Runtime", stateLabel(runtime.state)], ["Outpost source revision", setup.source_revision], ["Capture folder", setup.capture_root]]} />
      {active && <><Facts rows={[["Running model tag", active.metadata.model], ["Model digest", active.metadata.model_digest]]} />
        <details><summary>Runtime images and model settings</summary><DataText value={active.metadata} /></details></>}
      {Object.keys(setup.prepared).length > 0 && <details><summary>Prepared image identities</summary><DataText value={setup.prepared} /></details>}
      <div className="rec-actions"><button className="button" disabled={busy || runtime.state !== "stopped"} onClick={() => submit(root + "/prepare")}>Prepare</button></div>
      <label className="rec-field">Installed Ollama model tag<input value={model} onChange={e => setModel(e.target.value)} placeholder="name:tag" disabled={busy || runtime.state !== "stopped"} /></label>
      <label><input type="checkbox" checked={tools} onChange={e => setTools(e.target.checked)} disabled={busy || runtime.state !== "stopped"} /> Allow Outpost to offer supported tools for this session</label>
      <p>A tool is a named action Outpost may offer to the model. The actual request shows which tools were offered. The model can answer without choosing one.</p>
      <div className="rec-actions">
        <button className="button button--primary" disabled={busy || !model.trim() || !!missing.length || runtime.state !== "stopped"} onClick={() => submit(root + "/start", { model: model.trim(), tools_enabled: tools })}>Start</button>
        <button className="button" disabled={busy || runtime.state !== "running"} onClick={() => submit(root + "/check", { session_id: runtime.session_id })}>Check</button>
        <button className="button" disabled={busy || runtime.state === "stopped"} onClick={() => submit(root + "/stop", runtime.session_id ? { session_id: runtime.session_id } : {})}>Stop setup</button>
      </div>
      <p>Stop setup removes the temporary Outpost instance and its library. Saved captures remain available to inspect.</p>
      {runtime.error && <p role="alert">{runtime.error}</p>}
    </section>
    <IsolationReadings evidence={runtime.isolation} />
  </>;
}
