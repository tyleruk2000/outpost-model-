import { useState } from "react";
import { Link } from "react-router";
import { guideHref } from "../guides/guideSlugs";
import { Explained } from "../../components/ControlHelp";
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
  const draftKey = "modellab.recorder.modelTag:" + status.setup.capture_root;
  const [manualModel, setManualModel] = useState<string | null>(() => {
    try { return sessionStorage.getItem(draftKey); } catch { return null; }
  });
  const setModel = (tag: string) => {
    setManualModel(tag);
    try { sessionStorage.setItem(draftKey, tag); } catch { /* The field still works with browser storage disabled. */ }
  };
  const [tools, setTools] = useState(false);
  const { runtime, setup } = status;
  const assets = setup.model_assets;
  const verifiedHere = assets?.verified && assets.local_manifest === "matching";
  const model = manualModel ?? (verifiedHere ? assets.model : "");
  const download = status.operation?.kind === "model_assets" ? status.operation : null;
  const reading = download?.progress;
  const active = status.history.find(capture => capture.id === runtime.session_id);
  const missing = setup.missing_prepared_assets.map(asset => asset === "outpost" ? "Outpost" : asset);
  return <>
    <p>This experiment uses a separate Outpost library. Outpost and Ollama run offline during the experiment.</p>
    {assets && <section className="rec-section" aria-labelledby="rec-model-assets"><h2 id="rec-model-assets">Get a local model</h2>
      <p><Link to={guideHref("docs/glossary.md", "ollama")}>Ollama</Link> (a program that runs models on this computer) runs Qwen3 0.6B, an already-trained model. Its weights are learned numbers used to predict the next token. Outpost can later add passages from your documents to a question.</p>
      <Facts rows={[
        ["Model download", "About 523 MB of finished model files."],
        ["Model drive", "Allow about 1.1 GB of free space for the download and its verified copy."],
        ["Docker storage", "Allow extra space for Ollama’s official Linux image. This separate download varies in size by platform."],
      ]} />
      <p>The lab downloads over the internet only when you choose the button. It verifies the model files
        and saves them in <code>{assets.model_root}</code>. Other local Ollama sessions can use this copy.</p>
      {assets.verified && <p>Last verified on <time dateTime={assets.verified.checked_at}>{new Date(assets.verified.checked_at).toLocaleString("en-GB")}</time>.
        Start checks the installed runtime and selected model again.</p>}
      {assets.local_manifest === "conflict" && <p>The existing Qwen3 tag could not be matched to this model. A download preserves that tag.</p>}
      {assets.local_manifest === "incomplete" && <p>The local Qwen3 installation is incomplete. Choose the download button to finish installing it.</p>}
      {assets.local_manifest === "missing" && <p>The curated model tag is missing from the local store.</p>}
      {assets.local_manifest === "matching" && <p>The local store contains the curated model tag. The download action checks its files and runtime.</p>}
      {download?.state === "running" && <div aria-live="polite">
        <p>{download.cancel_requested ? "Cancelling the download and stopping the temporary Ollama process…" : reading?.label ?? "Checking the local runtime…"}</p>
        {reading?.digest && reading.completed !== null && reading.total !== null && reading.total > 0
          ? <progress aria-label="Current model file" max={reading.total} value={reading.completed} />
          : <progress aria-label="Model preparation in progress" />}
        {reading?.digest && reading.completed !== null && reading.total !== null && <p>
          Current model file <code>{reading.digest.slice(7, 19)}</code> · {reading.completed.toLocaleString("en-GB")} of {reading.total.toLocaleString("en-GB")} bytes. The bar measures this file only.
        </p>}
      </div>}
      {download?.state === "cancelled" && <p>The download was cancelled. Retry can reuse the files already received.</p>}
      <div className="rec-actions">
        {download?.state === "running" ? <Explained action="recorder.setup.cancel_download">
          {control => <button className="button" {...control} disabled={download.cancel_requested}
            onClick={() => submit(root + "/model-assets/" + encodeURIComponent(download.id) + "/cancel")}>Cancel model download</button>}
        </Explained> : <Explained action="recorder.setup.download">
          {control => <button className="button" {...control} disabled={busy || runtime.state !== "stopped"} onClick={() => submit(root + "/model-assets")}>
            {download?.state === "failed" || download?.state === "cancelled" ? "Retry model download" :
              verifiedHere ? "Check or restore Qwen3 and Ollama" : "Download Qwen3 0.6B and Ollama"}
          </button>}
        </Explained>}
        <Link to="/downloads">Downloads and tasks</Link>
      </div>
    </section>}
    <section className="rec-section"><h2>Set up the isolated instance</h2>
      <p>Prepare builds the Outpost and recorder helper images on the lab machine. This explicit step can download build dependencies.
        Start requires <Link to={guideHref("docs/glossary.md", "docker")}>Docker</Link> (a tool that runs programs in sealed containers), a locally installed Linux Ollama image and model weights, including the full model tag. Start never pulls a model.</p>
      {missing.length > 0 && <p>Missing prepared images: {missing.join(", ")}. Choose Prepare to build them.</p>}
      <Facts rows={[["Runtime", stateLabel(runtime.state)], ["Outpost source revision", setup.source_revision], ["Capture folder", setup.capture_root]]} />
      {active && <><Facts rows={[["Running model tag", active.metadata.model], ["Model digest", active.metadata.model_digest]]} />
        <details><summary>Runtime images and model settings</summary><DataText value={active.metadata} /></details></>}
      {Object.keys(setup.prepared).length > 0 && <details><summary>Prepared image identities</summary><DataText value={setup.prepared} /></details>}
      <div className="rec-actions"><Explained action="recorder.setup.prepare">
        {control => <button className="button" {...control} disabled={busy || runtime.state !== "stopped"} onClick={() => submit(root + "/prepare")}>Prepare</button>}
      </Explained></div>
      <Explained id="recorder.setup.model_tag">
        {control => <label className="rec-field">Installed Ollama model tag<input {...control} value={model} onChange={e => setModel(e.target.value)} placeholder="name:tag" disabled={busy || runtime.state !== "stopped"} /></label>}
      </Explained>
      <Explained id="recorder.setup.tools">
        {control => <label><input {...control} type="checkbox" checked={tools} onChange={e => setTools(e.target.checked)} disabled={busy || runtime.state !== "stopped"} /> Allow Outpost to offer supported tools for this session</label>}
      </Explained>
      <p>A tool is a named action Outpost may offer to the model. The actual request shows which tools were offered. The model can answer without choosing one.</p>
      <div className="rec-actions">
        <Explained action="recorder.setup.start">
          {control => <button className="button button--primary" {...control} disabled={busy || !model.trim() || !!missing.length || runtime.state !== "stopped"} onClick={() => submit(root + "/start", { model: model.trim(), tools_enabled: tools })}>Start</button>}
        </Explained>
        <Explained action="recorder.setup.check">
          {control => <button className="button" {...control} disabled={busy || runtime.state !== "running"} onClick={() => submit(root + "/check", { session_id: runtime.session_id })}>Check</button>}
        </Explained>
        <Explained action="recorder.setup.stop">
          {control => <button className="button" {...control} disabled={busy || runtime.state === "stopped"} onClick={() => submit(root + "/stop", runtime.session_id ? { session_id: runtime.session_id } : {})}>Stop setup</button>}
        </Explained>
      </div>
      <p>Stop setup removes the temporary Outpost instance and its library. Saved captures remain available to inspect.</p>
      {runtime.error && <p role="alert">{runtime.error}</p>}
    </section>
    <section className="rec-section">
      <h2>How the recorder works</h2>
      <GuideDiagram text={diagram} />
    </section>
    <IsolationReadings evidence={runtime.isolation} />
  </>;
}
