import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { ApiError } from "../../../api/client";
import { ErrorState, Loading } from "../../../components/StateViews";
import { useAccessRequired } from "../../access/session";
import { guideHref } from "../../guides/guideSlugs";
import { useMicroscopeSelection, type MicroscopeSelection } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import { CapturedReplay } from "./CapturedReplay";
import { cancelCapture, readCapture, startCapture, type CapturedStep, type Probe, type WorkingPhase } from "./debuggerApi";
import "./debugger.css";

const defaultProbe: Probe = {
  name: "tok_emb.weight", row: 0, column: 0, rows: 1, columns: 4, batch_row: 0, position: 0, layer: 0, head: 0,
};
const fields = [
  ["batch_row", "Batch row", 0, 3],
  ["position", "Input position", 0, 63],
  ["layer", "Layer index", 0, 3],
  ["head", "Head index", 0, 3],
  ["row", "Array row", 0, 511],
  ["column", "Array column", 0, 511],
  ["rows", "Array rows to capture", 1, 8],
  ["columns", "Array columns to capture", 1, 8],
] as const;

const phaseLabels: Record<WorkingPhase, string> = {
  preparing: "Checking the saved state and drawing its next batch",
  running: "Capturing the real training update",
  verifying: "Checking the capture against its saved source",
};
const recordLifetime = 15 * 60 * 1000;
const pollDelay = 350;
const statusBudget = 150;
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
    <button className="button button--primary" type="submit" disabled={busy}>
      {again ? "Run a new capture" : "Capture next update"}
    </button>
    <details className="debugger-detail">
      <summary>Choose an input position and parameter window</summary>
      <div className="debugger-fields">
        <label className="field">
          <span className="field__label">Parameter name</span>
          <input className="field__input" value={probe.name} disabled={busy} required maxLength={80}
            pattern="[a-z][a-z0-9_.]*" onChange={event => setProbe({ ...probe, name: event.target.value })} />
        </label>
        {fields.map(([name, label, min, max]) => <label className="field" key={name}>
          <span className="field__label">{label}</span>
          <input className="field__input" type="number" min={min} max={max} required disabled={busy}
            value={Number.isNaN(probe[name]) ? "" : probe[name]}
            onChange={event => setProbe({ ...probe, [name]: event.target.valueAsNumber })} />
        </label>)}
      </div>
      <p>Indices start at 0. A one-dimensional parameter uses row 0 and the column as its index.</p>
    </details>
  </form>;
}

function Session({ source, onReopen, onPrivateRefusal }: Callbacks & { source: MicroscopeSelection }) {
  const [state, setState] = useState<PanelState>({ kind: "idle" });
  const current = useRef<Attempt | null>(null);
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

  return <>
    <CaptureForm busy={state.kind === "working"} again={state.kind === "ready"} onCapture={probe => void capture(probe)} />
    {state.kind === "working" && <div className="debugger-controls">
      <Loading label={phaseLabels[state.phase]} />
      <button className="button" type="button" onClick={stop}>Stop capture</button>
    </div>}
    {state.kind === "cancelled" && <p role="status">Training capture stopped.</p>}
    {state.kind === "expired" && <p role="status">This capture expired. You can capture the selected step again.</p>}
    {state.kind === "error" && <>
      <ErrorState error={state.error} />
      {onReopen && state.error instanceof ApiError && stale.has(state.error.code) &&
        <button className="button" type="button" onClick={() => onReopen(source.step)}>Reopen step {source.step}</button>}
    </>}
    {state.kind === "ready" && <CapturedReplay key={state.capture.checksum} capture={state.capture} />}
  </>;
}

export function DebuggerPanel(callbacks: Callbacks) {
  const selection = useMicroscopeSelection();
  const accessRequired = useAccessRequired();
  const id = useId();
  return <section className="debugger-panel" aria-labelledby={id}>
    <h2 id={id}>Training debugger</h2>
    <p>Capture one scheduled update from a full saved CPU checkpoint. The replay shows the recorded operations and their values.</p>
    <details className="debugger-detail">
      <summary>Choose a save that can be captured</summary>
      <p>Try the <Link to="/train/lesson">short training experiment</Link> with a character tokeniser of up to 512 pieces.
        When its starting weights appear, open saved step 0 here.</p>
      <p>For your own run, choose CPU and keep Save starting weights on. Use at most 4 rows per batch, 64 input positions,
        512 vocabulary pieces, 4 layers, 4 heads, 128 features and 262,144 parameters. The checkpoint file must fit in 8 MiB.</p>
      <p>Step 0 holds the starting state. Later full saves also work when they contain the training state required for the next update.
        If your save used Apple GPU or is over these limits, start a smaller CPU run.</p>
      <p><Link to={guideHref("docs/inspect-training-update.md")}>Capture a training step from the terminal</Link></p>
    </details>
    {selection && !accessRequired ? <>
      <p>This capture uses the primary saved step {selection.primary.step}.</p>
      <Session key={JSON.stringify(selection)} source={selection.primary} {...callbacks} />
    </> : <p>Choose a verified saved step to capture its next update.</p>}
  </section>;
}
