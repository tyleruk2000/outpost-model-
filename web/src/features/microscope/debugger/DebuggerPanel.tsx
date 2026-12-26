import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { ApiError } from "../../../api/client";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { useAccessRequired } from "../../../api/accessSession";
import { guideHref } from "../../../content/guideSlugs";
import { useMicroscopeSelection, type MicroscopeSelection } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import { CapturedReplay } from "./CapturedReplay";
import { readVocabulary } from "../vocabulary";
import type { Piece } from "../prompt/promptApi";
import { cancelCapture, readCapture, startCapture, type CapturedStep, type Probe, type WorkingPhase } from "./debuggerApi";
import "./debugger.css";

const defaultProbe: Probe = {
  name: "tok_emb.weight", row: 0, column: 0, rows: 1, columns: 4, batch_row: 0, position: 0, layer: 0, head: 0,
};

const phaseLabels: Record<WorkingPhase, string> = {
  preparing: "Checking the saved state and drawing its next batch",
  running: "Capturing the real training update",
  verifying: "Checking the capture against its saved source",
};
const recordLifetime = 15 * 60 * 1000;
const pollDelay = 350;
// Reads for at least 180 seconds: longer than the server's own limits, 45 seconds for the
// capture plus up to 120 for its child's start (model_debugger_jobs.py and
// model_debugger_process.py, lab-016), so the server's answer is the one shown.
const statusBudget = Math.ceil(180_000 / pollDelay);
const stale = new Set(["checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "debugger_reply_mismatch"]);

type PanelState = { kind: "idle" | "cancelled" | "expired" }
  | { kind: "working"; phase: WorkingPhase }
  | { kind: "ready"; capture: CapturedStep }
  | { kind: "error"; error: unknown };

type Attempt = { source: MicroscopeSelection; controller: AbortController; token?: string };
type Callbacks = { onReopen?: (step: number) => void; onPrivateRefusal?: (value: true) => void };

function dispose(attempt: Attempt) {
  attempt.controller.abort();
  if (attempt.token) void cancelCapture(attempt.source, attempt.token).catch(() => undefined);
}

function wait(signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted();
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", cancel);
      resolve();
    }, pollDelay);
    function cancel() {
      window.clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener("abort", cancel, { once: true });
  });
}

function CaptureForm({ busy, again, onCapture }: {
  busy: boolean; again: boolean; onCapture: (probe: Probe) => void;
}) {
  const [probe, setProbe] = useState(defaultProbe);
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onCapture(probe);
  }
  return <form className="debugger-capture-form" onSubmit={submit}>
    {again ? <Explained action="microscope.debugger.capture_again">
      {control => <button {...control} className="button button--primary" type="submit" disabled={busy}>Run a new capture</button>}
    </Explained> : <Explained action="microscope.debugger.capture">
      {control => <button {...control} className="button button--primary" type="submit" disabled={busy}>Capture next update</button>}
    </Explained>}
    <details className="debugger-detail">
      <summary>Choose an input position and parameter window</summary>
      <div className="debugger-groups">
      <fieldset className="debugger-group">
        <legend>Follow one input</legend>
        <p className="debugger-group__note">Which sequence of the next batch is followed through the forward pass, which position in it is traced, and which layer and attention head are recorded for that position. Indices start at 0, here and in the weight window: batch row 0 is the first sequence.</p>
        <div className="debugger-fields">
          <Explained id="microscope.debugger.batch_row">
            {control => <label className="field">
              <span className="field__label">Batch row</span>
              <input {...control} className="field__input" type="number" min={0} max={3} required disabled={busy}
                value={Number.isNaN(probe.batch_row) ? "" : probe.batch_row}
                onChange={event => setProbe({ ...probe, batch_row: event.target.valueAsNumber })} />
            </label>}
          </Explained>
          <Explained id="microscope.debugger.position">
            {control => <label className="field">
              <span className="field__label">Input position</span>
              <input {...control} className="field__input" type="number" min={0} max={63} required disabled={busy}
                value={Number.isNaN(probe.position) ? "" : probe.position}
                onChange={event => setProbe({ ...probe, position: event.target.valueAsNumber })} />
            </label>}
          </Explained>
          <Explained id="microscope.debugger.layer">
            {control => <label className="field">
              <span className="field__label">Layer index</span>
              <input {...control} className="field__input" type="number" min={0} max={3} required disabled={busy}
                value={Number.isNaN(probe.layer) ? "" : probe.layer}
                onChange={event => setProbe({ ...probe, layer: event.target.valueAsNumber })} />
            </label>}
          </Explained>
          <Explained id="microscope.debugger.head">
            {control => <label className="field">
              <span className="field__label">Head index</span>
              <input {...control} className="field__input" type="number" min={0} max={3} required disabled={busy}
                value={Number.isNaN(probe.head) ? "" : probe.head}
                onChange={event => setProbe({ ...probe, head: event.target.valueAsNumber })} />
            </label>}
          </Explained>
        </div>
      </fieldset>
      <fieldset className="debugger-group">
        <legend>Record one weight window</legend>
        <p className="debugger-group__note">A window of one saved weight array, recorded at each stage of the update: its value before, its gradient, AdamW's moments and its value after. A one-dimensional parameter uses row 0.</p>
        <div className="debugger-fields">
          <Explained id="microscope.debugger.name">
            {control => <label className="field">
              <span className="field__label">Parameter name</span>
              <input {...control} className="field__input" value={probe.name} disabled={busy} required maxLength={80}
                pattern="[a-z][a-z0-9_.]*" onChange={event => setProbe({ ...probe, name: event.target.value })} />
            </label>}
          </Explained>
          <Explained id="microscope.debugger.row">
            {control => <label className="field">
              <span className="field__label">Array row</span>
              <input {...control} className="field__input" type="number" min={0} max={511} required disabled={busy}
                value={Number.isNaN(probe.row) ? "" : probe.row}
                onChange={event => setProbe({ ...probe, row: event.target.valueAsNumber })} />
            </label>}
          </Explained>
          <Explained id="microscope.debugger.column">
            {control => <label className="field">
              <span className="field__label">Array column</span>
              <input {...control} className="field__input" type="number" min={0} max={511} required disabled={busy}
                value={Number.isNaN(probe.column) ? "" : probe.column}
                onChange={event => setProbe({ ...probe, column: event.target.valueAsNumber })} />
            </label>}
          </Explained>
          <Explained id="microscope.debugger.rows">
            {control => <label className="field">
              <span className="field__label">Array rows to capture</span>
              <input {...control} className="field__input" type="number" min={1} max={8} required disabled={busy}
                value={Number.isNaN(probe.rows) ? "" : probe.rows}
                onChange={event => setProbe({ ...probe, rows: event.target.valueAsNumber })} />
            </label>}
          </Explained>
          <Explained id="microscope.debugger.columns">
            {control => <label className="field">
              <span className="field__label">Array columns to capture</span>
              <input {...control} className="field__input" type="number" min={1} max={8} required disabled={busy}
                value={Number.isNaN(probe.columns) ? "" : probe.columns}
                onChange={event => setProbe({ ...probe, columns: event.target.valueAsNumber })} />
            </label>}
          </Explained>
        </div>
      </fieldset>
      </div>
    </details>
  </form>;
}

function Session({ source, onReopen, onPrivateRefusal }: Callbacks & { source: MicroscopeSelection }) {
  const [state, setState] = useState<PanelState>({ kind: "idle" });
  const current = useRef<Attempt | null>(null);
  const vocabulary = useRef<Piece[] | undefined>(undefined);
  usePlaybackReadiness(state.kind === "working" ? "pending" : state.kind === "error" ? "failed" : "ready");

  useEffect(() => () => {
    if (current.current) dispose(current.current);
    current.current = null;
  }, []);

  useEffect(() => {
    if (state.kind !== "ready") return;
    const timer = window.setTimeout(() => setState(value => value === state ? { kind: "expired" } : value), recordLifetime);
    return () => window.clearTimeout(timer);
  }, [state]);

  function stop() {
    if (current.current) dispose(current.current);
    current.current = null;
    setState({ kind: "cancelled" });
  }

  async function capture(probe: Probe) {
    if (current.current) return;
    const attempt: Attempt = { source, controller: new AbortController() };
    current.current = attempt;
    const { signal } = attempt.controller;
    setState({ kind: "working", phase: "preparing" });
    try {
      // The bounded start receipt has no frame data. Keep it receivable so
      // disposal during admission can cancel the newly acknowledged job.
      attempt.token = (await startCapture(source, probe)).token;
      if (signal.aborted) { dispose(attempt); return; }
      for (let count = 0; count < statusBudget; count++) {
        if (count > 0) await wait(signal);
        const status = await readCapture(source, attempt.token, probe, signal);
        signal.throwIfAborted();
        if (status.phase === "ready") {
          // The piece names only label IDs already in the capture: a failed read leaves them out.
          vocabulary.current ??= await readVocabulary(source, signal);
          signal.throwIfAborted();
          setState({ kind: "ready", capture: status.capture });
          return;
        }
        if (status.phase === "cancelled") {
          setState({ kind: "cancelled" });
          return;
        }
        setState({ kind: "working", phase: status.phase });
      }
      throw new ApiError({ status: 503, code: "debugger_poll_deadline", message: "The training capture took too long.",
        hint: "Try a smaller saved model." });
    } catch (error) {
      if (!signal.aborted) {
        dispose(attempt);
        if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal?.(true);
        setState({ kind: "error", error });
      }
    } finally {
      if (current.current === attempt) current.current = null;
    }
  }

  // The replay comes first once there is one: the evidence, then the controls that
  // make a new capture. The form keeps its slot, so its choices survive a capture.
  return <>
    {state.kind === "ready" && <CapturedReplay key={state.capture.checksum} capture={state.capture} pieces={vocabulary.current} />}
    <div className="debugger-capture" role="group" aria-label="Capture">
    <CaptureForm busy={state.kind === "working"} again={state.kind === "ready"} onCapture={probe => void capture(probe)} />
    {state.kind === "working" && <div className="debugger-controls">
      <Loading label={phaseLabels[state.phase]} />
      <Explained action="microscope.debugger.stop">
        {control => <button {...control} className="button" type="button" onClick={stop}>Stop capture</button>}
      </Explained>
    </div>}
    {state.kind === "cancelled" && <p role="status">Training capture stopped.</p>}
    {state.kind === "expired" && <p role="status">This capture expired. You can capture the selected step again.</p>}
    {state.kind === "error" && <>
      <ErrorState error={state.error} />
      {onReopen && state.error instanceof ApiError && stale.has(state.error.code) &&
        <Explained action="microscope.saved.reopen">
          {control => <button {...control} className="button" type="button" onClick={() => onReopen(source.step)}>{`Reopen step ${source.step}`}</button>}
        </Explained>}
    </>}
    </div>
  </>;
}

export function DebuggerPanel(callbacks: Callbacks) {
  const selection = useMicroscopeSelection();
  const accessRequired = useAccessRequired();
  const id = useId();
  return <section className="debugger-panel" aria-labelledby={id}>
    <h2 id={id}>Training debugger</h2>
    <p>Capture one scheduled update from a full saved CPU checkpoint. The replay shows the recorded operations and their values.</p>
    {selection && !accessRequired ? <>
      <p>This capture uses the primary saved step {selection.primary.step}.</p>
      <Session key={JSON.stringify(selection)} source={selection.primary} {...callbacks} />
    </> : <p>Choose a verified saved step to capture its next update.</p>}
    <details className="debugger-detail">
      <summary>Choose a save that can be captured</summary>
      <p>Try the <Link to="/train/lesson">short training experiment</Link> with a character tokeniser of up to 512 tokens.
        When its starting weights appear, open saved step 0 here.</p>
      <p>For your own run, choose CPU and keep Save starting weights on. Use at most 4 rows per batch, 64 input positions,
        512 vocabulary tokens, 4 layers, 4 heads, 128 features and 262,144 parameters. The checkpoint file must fit in 8 MiB.</p>
      <p>Step 0, when the run saved its starting weights, holds the starting state. Later full saves also work when they contain the training state required for the next update.
        If your save used Apple GPU or is over these limits, start a smaller CPU run.</p>
      <p><Link to={guideHref("docs/inspect-training-update.md")}>Capture a training step from the terminal</Link></p>
    </details>
  </section>;
}
