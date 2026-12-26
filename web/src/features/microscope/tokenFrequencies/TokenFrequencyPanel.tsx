import { useEffect, useRef, useState, type FormEvent } from "react";
import { Explained } from "../../../components/ControlHelp";
import { Link } from "react-router";
import { ApiError } from "../../../api/client";
import { formatCount } from "../../../components/format";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { guideHref } from "../../../content/guideSlugs";
import { useMicroscopeSelection, type MicroscopeSelection } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import { FrequencyReadout } from "./FrequencyReadout";
import {
  cancelCount, claimCount, frequencyRequest, readCountStatus, startCount,
  type FrequencyResult, type FrequencyStatus, type FrequencyTicket, type Split,
} from "./tokenFrequencyApi";
import "./tokenFrequencies.css";

type PanelProps = { onReopen: (step: number) => void; onPrivateRefusal?: (value: true) => void };
type ActiveCount = { controller: AbortController; ticket?: FrequencyTicket };

const reopenCodes = new Set([
  "checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "token_frequency_identity_mismatch",
]);

function stop(active: ActiveCount) {
  active.controller.abort();
  if (active.ticket) void cancelCount(active.ticket).catch(() => {});
}

function statusError(status: FrequencyStatus) {
  return new ApiError({
    status: 409,
    code: status.error?.code ?? "token_frequency_job_unavailable",
    message: status.error?.message ?? "This token count is no longer available.",
    hint: status.error?.hint ?? "Start a new count from the selected saved step.",
  });
}

function progressLabel(status: FrequencyStatus | undefined) {
  if (status?.phase === "counting" && status.done !== undefined && status.total !== undefined) {
    return `Counted ${formatCount(status.done)} of ${formatCount(status.total)} stored IDs`;
  }
  return status?.state === "ready" ? "Checking the recorded input again before showing the count"
    : "Verifying the recorded input";
}

function Workspace({ selection, onReopen, onPrivateRefusal }: PanelProps & { selection: MicroscopeSelection }) {
  const [split, setSplit] = useState<Split>("train");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<FrequencyStatus>();
  const [failure, setFailure] = useState<unknown>();
  const [result, setResult] = useState<FrequencyResult>();
  usePlaybackReadiness(busy ? "pending" : failure ? "failed" : "ready");
  const active = useRef<ActiveCount>(null);

  useEffect(() => () => {
    const count = active.current;
    active.current = null;
    if (count) stop(count);
  }, []);

  function clear() {
    const count = active.current;
    active.current = null;
    if (count) stop(count);
    setBusy(false);
    setStatus(undefined);
    setFailure(undefined);
    setResult(undefined);
  }

  async function run() {
    if (active.current) return;
    const count: ActiveCount = { controller: new AbortController() };
    const { signal } = count.controller;
    active.current = count;
    setBusy(true);
    setResult(undefined);
    setFailure(undefined);
    setStatus(undefined);
    try {
      const started = await startCount(frequencyRequest(selection, split));
      count.ticket = started.ticket;
      if (signal.aborted) {
        stop(count);
        return;
      }
      let next = started.status;
      while (next.state === "running") {
        setStatus(next);
        next = await readCountStatus(started.ticket, signal);
        if (next.state === "running") {
          setStatus(next);
          await new Promise(resolve => setTimeout(resolve, 250));
          signal.throwIfAborted();
        }
      }
      if (next.state !== "ready") throw statusError(next);
      setStatus(next);
      const answer = await claimCount(started.ticket, signal);
      if (!signal.aborted) setResult(answer);
    } catch (error) {
      if (signal.aborted) return;
      stop(count);
      if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal?.(true);
      setFailure(error);
    } finally {
      if (active.current === count) {
        active.current = null;
        setBusy(false);
      }
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void run();
  }

  const code = failure instanceof ApiError ? failure.code : undefined;
  const reopen = code !== undefined && reopenCodes.has(code);
  return <section className="token-frequency-panel" aria-labelledby="token-frequency-title">
    <header>
      <h2 id="token-frequency-title">Token frequencies</h2>
      <p>Count every ID in one verified input split recorded with the primary saved model.</p>
    </header>
    <form className="token-frequency-actions" onSubmit={submit}>
      <Explained id="microscope.frequencies.split">
        {control => <label className="field">
          <span className="field__label">Dataset split</span>
          <select {...control} className="field__input" value={split} onChange={event => {
            clear();
            setSplit(event.currentTarget.value === "val" ? "val" : "train");
          }}>
            <option value="train">Training</option>
            <option value="val">Validation</option>
          </select>
        </label>}
      </Explained>
      <Explained action="microscope.frequencies.count">
        {control => <button {...control} type="submit" className="button button--primary" disabled={busy}>Count tokens</button>}
      </Explained>
      {busy && <Explained action="microscope.frequencies.cancel">
        {control => <button {...control} type="button" className="button" onClick={clear}>Cancel count</button>}
      </Explained>}
    </form>
    <details className="token-frequency-details">
      <summary>Why count tokens?</summary>
      <p>The run’s frozen tokeniser gives each token an ID. Counting the saved IDs shows which tokens the stored split
        contains and how often they appear. The training split supplies examples for weight updates. The validation split
        supplies examples for measuring loss.</p>
      <p>Each occurrence is one position in the stored split. Training batches can revisit those positions. Vocabulary size
        counts the available IDs, including unused ones. BPE merge counts describe choices made while fitting a tokeniser.</p>
      <p>Count tokens verifies the saved input and frozen vocabulary. It reads up to {formatCount(8_388_608)} IDs.
        A count with unavailable or changed evidence stops with an explanation.</p>
      <p><Link to={guideHref("docs/count-saved-tokens.md")}>Count saved tokens from a terminal</Link></p>
    </details>
    {busy && <Loading label={progressLabel(status)} />}
    {failure !== undefined && <>
      <ErrorState error={failure} retry={reopen || code === "private_training_data" ? undefined : () => void run()} />
      {reopen && <Explained action="microscope.saved.reopen">
        {control => <button {...control} className="button" type="button" onClick={() => onReopen(selection.step)}>
          {`Reopen step ${selection.step}`}
        </button>}
      </Explained>}
    </>}
    {!busy && failure === undefined && !result && <Empty title="Choose a split to count"
      hint="Counting starts when you select Count tokens. The result includes every ID in the frozen vocabulary." />}
    {result && <FrequencyReadout result={result} />}
  </section>;
}

export function TokenFrequencyPanel(props: PanelProps) {
  const pair = useMicroscopeSelection();
  if (!pair) return null;
  const { primary, comparison } = pair;
  const key = JSON.stringify([primary.runId, primary.step, primary.revision, primary.confirmPrivate,
    comparison?.runId, comparison?.step, comparison?.revision, comparison?.confirmPrivate]);
  return <Workspace key={key} selection={primary} {...props} />;
}
