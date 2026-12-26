import { useIsMutating, useQueryClient, type UseQueryResult } from "@tanstack/react-query";
import { readLessonPhrase } from "../train/index.lessonPhrase";
import { type FormEvent, useCallback, useId, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api, ApiError } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { RunInfo, RunMetrics } from "../../api/types";
import { useLimits } from "../../api/limits";
import { Explained } from "../../components/ControlHelp";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { ErrorState, Loading } from "../../components/StateViews";
import { archiveOffline } from "../../components/ArchiveNotice";
import { isActive, runActionKey, runPath, runQuery } from "../../api/runQueries";
import { timelinePath } from "./Timeline";
import { TrainingLessonEvidence } from "./TrainingLessonEvidence";
import type { LessonComparison } from "./trainingLessonModel";
import "../train/trainingLesson.css";
import { focusIsLost } from "../../components/focusKeeper";

const planned = [0, 12, 24];

type Selection = { earlier: number; later: number | null; locked: boolean };
type Comparison = { status: "pending" | "stale" } | { status: "error"; error: unknown } | { status: "ready"; result: LessonComparison };

function stepLabel(step: number): string {
  return step === 0 ? "Step 0 · before any updates" : `Step ${step} · after ${step} ${step === 1 ? "update" : "updates"}`;
}

/** The options of a checkpoint select: the saved steps, and the chosen one if it is not (yet) saved. */
function StepOptions({ value, steps, waitingToSave = false }: { value: number | null; steps: number[]; waitingToSave?: boolean }) {
  return <>
    <option value="" disabled>Choose a saved step</option>
    {value !== null && !steps.includes(value) && <option value={value} disabled>
      Step {value} · {waitingToSave ? "waiting to save" : "unavailable"}
    </option>}
    {steps.map(step => <option key={step} value={step}>{stepLabel(step)}</option>)}
  </>;
}

export function TrainingLessonResult({ run, metrics }: { run: RunInfo; metrics: UseQueryResult<RunMetrics, Error> }) {
  const helpId = useId();
  const client = useQueryClient();
  const consent = usePrivateModelConsent(run.id, runPrivacyWarning(run));
  const continuing = useIsMutating({
    mutationKey: runActionKey(run.id), exact: true, predicate: mutation => mutation.state.variables === "continue",
  }) > 0;
  const offline = archiveOffline(run);
  const active = isActive(run);
  const [transfer, setTransfer] = useState(false);
  const storageBusy = transfer || run.checkpoint_operation_pending === true;
  const [statusFromEvent, setStatusFromEvent] = useState<RunInfo["status"] | null>(null);
  const running = active || continuing || statusFromEvent === "running" || statusFromEvent === "paused" || statusFromEvent === "queued";
  const steps = [...run.checkpoints].sort((a, b) => a - b);
  const lastEvaluated = steps.findLast(step => step > 0 && metrics.data?.evals.some(row => row.step === step)) ?? null;
  const [selection, setSelection] = useState<Selection>({ earlier: 0, later: null, locked: false });
  // The finished run can arrive before its final metrics. Follow newer measured
  // steps until the person chooses or compares, and keep any missing selection.
  if (!running && !storageBusy && !selection.locked && lastEvaluated !== null &&
    (selection.later === null || (steps.includes(selection.later) && lastEvaluated > selection.later))) {
    setSelection(current => ({ ...current, later: lastEvaluated }));
  }
  const { earlier, later } = selection;
  const missing = !steps.includes(earlier) || (later !== null && !steps.includes(later));
  const waitingForInitial = running && run.step === 0 && steps.length === 0 && !selection.locked && later === null;
  const invalidOrder = later !== null && earlier >= later;
  // The phrase written on the lesson page before training, if this tab kept one.
  const [draft, setDraft] = useState(() => readLessonPhrase(run.id));
  const bytes = new TextEncoder().encode(draft).byteLength;
  // The server's limit (`GET /api/limits`, `text_limits.TRAINING_LESSON_PROMPT`); unknown while it loads.
  const promptLimits = useLimits();
  const promptLimit = promptLimits.data?.text.training_lesson_prompt.bytes;
  const tooLong = promptLimit === undefined || bytes > promptLimit;
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const request = useRef<AbortController | null>(null);
  const compareButton = useRef<HTMLButtonElement>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const returnFocus = useRef(false);

  const clear = useCallback((invalidate = false) => {
    request.current?.abort();
    request.current = null;
    setComparison(previous => invalidate && previous && previous.status !== "error" ? { status: "stale" } : null);
  }, []);

  // These observable parts of RunInfo may change through a query refresh even
  // when the originating event was unavailable to this tab.
  const scope = JSON.stringify([consent.scope, consent.confirmed, running, offline, storageBusy,
    run.status, run.step, run.archived, run.archive_connected, run.checkpoint_location_connected,
    run.config.checkpoint_location_id, steps.includes(earlier), later !== null && steps.includes(later)]);
  const previousScope = useRef(scope);
  const scopeChanged = previousScope.current !== scope;
  useLayoutEffect(() => {
    if (previousScope.current === scope) return;
    previousScope.current = scope;
    clear(true);
  }, [scope, clear]);
  useLayoutEffect(() => () => {
    request.current?.abort();
    request.current = null;
  }, []);

  useLiveEvents(event => {
    if (!("run_id" in event) || event.run_id !== run.id) return;
    if (event.type === "storage.progress") {
      setTransfer(event.status === "running");
      clear(true);
    } else if (event.type === "run.status") {
      setStatusFromEvent(event.status);
      clear(true);
    } else if (event.type === "run.checkpoint" && (event.step === earlier || event.step === later)) {
      clear(true);
    }
  }, { onResync: () => { setTransfer(false); setStatusFromEvent(null); clear(true); } });

  const shown = scopeChanged || consent.blocked ? null : comparison;
  const pending = shown?.status === "pending";
  const canCompare = !pending && !running && !offline && !storageBusy && !missing && !invalidOrder &&
    later !== null && !consent.blocked && bytes > 0 && !tooLong;

  useLayoutEffect(() => {
    if (shown?.status === "ready" &&
      (document.activeElement === compareButton.current || focusIsLost())) {
      resultHeading.current?.focus();
    }
    if (returnFocus.current && !pending) {
      returnFocus.current = false;
      compareButton.current?.focus();
    }
  }, [shown, pending]);

  const compare = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canCompare || later === null || request.current) return;
    const control = new AbortController();
    request.current = control;
    setSelection(current => current.locked ? current : { ...current, locked: true });
    setComparison({ status: "pending" });
    try {
      const result = await api.post<LessonComparison>(`${runPath(run.id)}/training-lesson`, {
        earlier_step: earlier, later_step: later, text: draft,
        ...(consent.confirmed ? { confirm_private: true } : {}),
      }, { signal: control.signal });
      if (request.current !== control || control.signal.aborted) return;
      if (result.run_id !== run.id || result.earlier.step !== earlier || result.later.step !== later) {
        throw new Error("The server returned different saved steps. Compare again to retry your selection.");
      }
      setComparison({ status: "ready", result });
    } catch (error) {
      if (request.current !== control || control.signal.aborted) return;
      setComparison({ status: "error", error });
      if (error instanceof ApiError && [403, 404, 409].includes(error.status)) {
        void client.invalidateQueries({ queryKey: runQuery(run.id).queryKey, exact: true });
      }
    } finally {
      if (request.current === control) request.current = null;
    }
  };

  const latestUpdate = running ? Math.max(run.step, metrics.data?.steps.at(-1)?.step ?? 0) : run.step;
  const stages: FlowStep[] = [
    { label: "Save the starting weights", detail: "Step 0 · before any practice", visual: "save",
      why: "The checkpoint keeps the actual starting numbers from this run." },
    { label: "Updates on training text", detail: `${latestUpdate} of ${run.total_steps} updates recorded`, visual: "adjust",
      why: "The model uses the actual next token to check its guesses and adjust many weights." },
    { label: "Evaluate at scheduled saves", detail: "Training text and held-back text", visual: "compare",
      why: "The held-back text gives the model another set of examples to be measured on." },
  ];
  const pairParams = !offline && !storageBusy && !missing && !invalidOrder && later !== null
    ? new URLSearchParams({ run: run.id, run2: run.id, step: String(earlier), step2: String(later), panel: "compare" })
    : null;

  const changeStep = (side: "earlier" | "later", step: number) => {
    clear();
    setSelection(current => ({ ...current, [side]: step, locked: true }));
  };

  return <section className="training-lesson" aria-labelledby="training-lesson-result">
    <header className="training-lesson__intro">
      <h2 id="training-lesson-result">From saved starting weights to trained weights</h2>
      <p>What changed after the model practised? Give the same text to two exact saved steps, then compare their chances, weights, loss and samples.</p>
    </header>
    <LearningFlow label="What this run records" steps={stages} />
    <ol className="training-lesson__milestones" aria-label="Planned checkpoints">
      {planned.map(step => <li key={step}>
        <strong>{stepLabel(step)}</strong>
        <span>{steps.includes(step) ? (metrics.isPending ? "Saved · checking measurements" : metrics.data?.evals.some(row => row.step === step) ? "Saved and measured" : "Saved · measurement row unavailable")
          : running ? "Waiting to save" : "Unavailable"}</span>
      </li>)}
    </ol>

    <form className="training-lesson__card" onSubmit={compare}>
      <h3>Compare two saved steps</h3>
      {running && <p role="status">{run.status === "queued"
        ? `Waiting in the training queue${run.queue_position == null ? "" : ` at position ${run.queue_position}`}.`
        : "Comparisons open when the run has settled."}</p>}
      {storageBusy && <p role="status">Wait for the saved weights to finish moving before comparing.</p>}
      {offline && <p role="status">Reconnect the original folder or archive in <Link to="/storage">Storage</Link> to compare its checkpoints.</p>}
      {metrics.isPending && <Loading label="Loading the saved measurements" />}
      {steps.length < 2 && <p className="field__help">{steps.length === 0 ? "No checkpoints are saved yet." : "Only one checkpoint is saved."} You need two saved steps to compare.</p>}
      <div className="training-lesson__fields">
        <Explained id="runs.lesson.earlier">
          {control => <label className="field">
            <span className="field__label">Earlier checkpoint</span>
            <select {...control} className="field__input" value={earlier} onChange={event => changeStep("earlier", Number(event.target.value))}>
              <StepOptions value={earlier} steps={steps} waitingToSave={waitingForInitial} />
            </select>
          </label>}
        </Explained>
        <Explained id="runs.lesson.later">
          {control => <label className="field">
            <span className="field__label">Later checkpoint</span>
            <select {...control} className="field__input" value={later ?? ""} onChange={event => changeStep("later", Number(event.target.value))}>
              <StepOptions value={later} steps={steps} />
            </select>
          </label>}
        </Explained>
      </div>
      {missing && !waitingForInitial && <p role="status">A selected checkpoint is unavailable. Choose an available saved step to continue.</p>}
      {invalidOrder && <p role="status">Choose a later checkpoint with more updates than the earlier one.</p>}
      <Explained id="runs.lesson.text">
        {control => <label className="field">
          <span className="field__label">Text to continue</span>
          <textarea {...control} className="field__input training-lesson__prompt" value={draft} rows={2} autoComplete="off"
            aria-describedby={`${control["aria-describedby"]} ${helpId}`} aria-invalid={tooLong || undefined}
            onChange={event => { clear(); setDraft(event.target.value); }} />
        </label>}
      </Explained>
      <p id={helpId} className="field__help">{promptLimit === undefined ? (promptLimits.isError ? "The server's limit for this text could not be read; reload the page to compare." : "Reading the server's limit for this text…")
        : <>{bytes} of {promptLimit} bytes. </>}{promptLimit === undefined ? null : tooLong ? "Shorten the text to compare." : "Try the phrase you chose before training. Spaces count and some characters take several bytes."}</p>
      {consent.notice}
      <div className="training-lesson__actions">
        <Explained action="runs.lesson.compare">
          {control => <button {...control} type="submit" ref={compareButton} className="button button--primary" disabled={!canCompare}>Compare saved steps</button>}
        </Explained>
        {pending && <Explained action="runs.lesson.cancel">
          {control => <button {...control} type="button" className="button" onClick={() => { returnFocus.current = true; clear(); }}>Cancel comparison</button>}
        </Explained>}
      </div>
      {pending && <Loading label="Reading the two saved checkpoints" />}
      {shown?.status === "error" && <ErrorState error={shown.error} />}
      {shown?.status === "stale" && <p role="status">The comparison was cleared. Compare the selected steps again to read their current weights.</p>}
    </form>

    {shown?.status === "ready" && <TrainingLessonEvidence result={shown.result} heading={resultHeading} />}
    <nav className="training-lesson__links" aria-label="Look deeper at training">
      {!offline && <Link to={timelinePath(run.id)}>Open Timeline</Link>}
      {pairParams && <Link to={`/explore?${pairParams}`}>Open Explore Compare</Link>}
      <Link to="/learn?lesson=loss-and-evaluation">Learn how loss is measured</Link>
    </nav>
  </section>;
}
