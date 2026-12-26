/**
 * The top of a run: its status and progress, the controls that apply to it now, and,
 * for a run that failed, what went wrong and what to do.
 *
 * Pause, Resume and Stop apply to the run that is training; Continue carries an
 * interrupted, stopped or failed run on from its last checkpoint. The server answers
 * each with the run as it now is; a refusal is shown here, beside the controls.
 */

import { GlossedText } from "../../components/GlossedText";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import type { RunInfo, RunStepRow } from "../../api/types";
import { formatCount } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { ArchiveNotice } from "../../components/ArchiveNotice";
import { RecentWork } from "../microscope/metrics/RecentWork";
import { useRecentUpdates } from "../microscope/metrics/recentUpdates";
import { switchesOn } from "../train/form";
import { kindsQuery } from "../../api/trainQueries";
import { metricsKey } from "./metrics";
import { isActive, RESUMABLE, type RunAction, runAction, runActionKey, stoppedByLab } from "../../api/runQueries";
import { queueStart, queueWords } from "./RunList";
import { RunStatusWord } from "./RunStatusWord";
import { useNarrowScreen } from "../../components/useNarrowScreen";

const NOTHING = () => undefined;

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

/** A tenth of `rate`, but no lower than `minimum` (the Train form's own limit), and whether it was raised to it. */
export function retryRate(rate: number, minimum: number | null): { rate: number; atMinimum: boolean } {
  const tenth = Number.parseFloat((rate / 10).toPrecision(6));
  return minimum !== null && tenth < minimum ? { rate: minimum, atMinimum: true } : { rate: tenth, atMinimum: false };
}

/**
 * The Train form's address, filled with this run's settings and a tenth of its
 * learning rate, raised to `minimum` (the field's lowest) if a tenth is below it, so
 * the form opens with a value it accepts.
 */
export function retryAddress(run: RunInfo, minimum: number | null = null): string {
  const params = new URLSearchParams();
  for (const [name, value] of Object.entries(run.config)) {
    if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") params.set(name, String(value));
  }
  const rate = run.config.learning_rate;
  if (typeof rate === "number") params.set("learning_rate", String(retryRate(rate, minimum).rate));
  return `/train?${params}`;
}

export interface RunHeaderProps {
  run: RunInfo;
  /** The latest step reported, for its speed; undefined before the first. */
  latest?: RunStepRow | undefined;
}

export function RunHeader({ run, latest }: RunHeaderProps) {
  const narrow = useNarrowScreen(NOTHING);
  const client = useQueryClient();
  // The learning rate's lowest value on the Train form, so a suggested retry stays within it.
  const kinds = useQuery(kindsQuery);
  const fields = kinds.data?.find((kind) => kind.id === run.kind)?.settings.fields ?? [];
  const rateField = fields.find((field) => field.name === "learning_rate");
  const removed = switchesOn(fields, run.config);
  const rateMinimum = rateField?.min ?? null;
  const retry = typeof run.config.learning_rate === "number" ? retryRate(run.config.learning_rate, rateMinimum) : null;
  // Set when Stop is accepted: the run saves a checkpoint before it stops.
  const [stopAsked, setStopAsked] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  // What the server will demand before Continue opens private input again
  // (training/continue_confirmation.py), whatever the run's kind.
  const privateContinue = run.continue_confirmation ?? null;
  const recent = useRecentUpdates(run.id, run.status === "running" && !stopAsked);
  const speed = recent.at(-1)?.tokens_per_s;
  const action = useMutation({
    mutationKey: runActionKey(run.id),
    mutationFn: (name: RunAction) => runAction(run.id, name, confirmed),
    onSuccess: (updated, name) => {
      client.setQueryData(["runs", run.id], updated);
      void client.invalidateQueries({ queryKey: ["runs"], exact: true });
      if (name === "stop") setStopAsked(true);
      // Carrying on drops the rows after the checkpoint it starts from.
      if (name === "continue") {
        setStopAsked(false);
        setConfirmed(false);
        void client.invalidateQueries({ queryKey: metricsKey(run.id) });
      }
    },
  });

  const active = isActive(run);
  const resumable = RESUMABLE.has(run.status);
  const lastCheckpoint = run.checkpoints[run.checkpoints.length - 1];
  // The stored step is refreshed only at checkpoints and changes of status; while the
  // run trains, its live rows are further on.
  const step = active ? Math.max(run.step, latest?.step ?? 0) : run.step;
  const fraction = run.total_steps > 0 ? Math.min(1, step / run.total_steps) : 0;
  const busy = action.isPending;
  const canContinue = run.kind !== "gpt2_lora" && resumable && !run.archived && run.checkpoint_location_connected !== false && run.token_location_connected !== false;
  // The named location that keeps Continue away while it is disconnected, if any.
  const offlinePlace = run.checkpoint_location_connected === false ? String(run.config.checkpoint_location_name ?? "its saved-weights location")
    : run.token_location_connected === false ? String(run.config.token_location_name ?? "its token-file location") : null;

  /** What every run control's button shares; its `data-action` comes from the `Explained` around it. */
  const props = (name: RunAction, primary = false) => ({
    type: "button" as const,
    className: `button${primary ? " button--primary" : ""}`,
    disabled: busy || (name === "continue" && privateContinue !== null && !confirmed),
    onClick: () => action.mutate(name),
  });

  // Pause, Resume and Stop are explained only while the run can still use them.
  // A queued run has not started, so only Stop applies: it takes the run out of the queue.
  const queued = run.status === "queued";
  const place = `it ${run.queue_position ? `is ${queueWords(run.queue_position)} and ` : ""}${queueStart(run.queue_position)}`;
  const origin = run.sent_by ? "sent here by another lab" : "created on Train";
  const about = <p className="run-header__note"><GlossedText text={`This run is one training attempt ${origin}.` + " A step updates the weights once; the progress count shows updates completed, not a percentage of knowledge learned." + (queued ? ` It has not started: ${place}. Stop takes it out of the queue.` : active ? " Pause waits between updates; Resume carries on. Stop ends the attempt and saves a checkpoint when possible." : "")} terms={[["checkpoint", "Checkpoint"], ["weights", "Parameter"], ["step", "Step"]]} /></p>;
  return (
    <section className="run-header" aria-label="Run status">
      <ArchiveNotice run={run} restore />
      {run.token_location_connected != null && <p className="note">Training token file on {String(run.config.token_location_name ?? "the chosen location")}.
        {run.token_location_connected ? " Connected." : " Disconnected. Reconnect that folder before continuing training. Saved weights on a connected disk can still be opened."}</p>}
      {/* On a phone the paragraph is folded, so the loss curve starts in the first screen. */}
      {narrow ? <details className="run-header__about">
        <summary>{queued ? "What a step and Stop mean" : active ? "What a step, Pause and Stop mean" : "What a step means"}</summary>
        {about}
      </details> : about}
      {run.sent_by ? <p className="note run-header__sent-by">Sent by {run.sent_by.name || "another lab"}. It trains in this lab like any other run, and you can stop or delete it here.</p> : null}
      <div className="run-header__status">
        <RunStatusWord status={run.status} />
        <span className="progress">
          <span className="progress__bar run-header__bar" role="progressbar" aria-label="Steps taken" aria-valuemin={0} aria-valuemax={run.total_steps} aria-valuenow={step}>
            <span className="progress__fill" style={{ inlineSize: `${fraction * 100}%` }} />
          </span>
          <span className="progress__text">
            step {formatCount(step)} of {formatCount(run.total_steps)}
          </span>
        </span>
        {speed !== undefined && Number.isFinite(speed) && speed > 0
          ? <span className="run-header__speed num">{speeds.format(speed)} tokens/s</span> : null}
        {stopAsked && active ? <span className="run-header__note">Saving a checkpoint, then stopping…</span> : null}
      </div>
      {!stopAsked && <RecentWork run={run} updates={recent} />}
      {removed.length > 0 ? (
        <p className="run-header__removed">
          Built with parts removed: {removed.join(", ")}. See Break it on the Train screen for what each leaves out.
        </p>
      ) : null}
      {/* Why the run ended or what to watch, before the buttons that act on it. */}
      {run.status === "failed" && run.error ? (
        <div className="run-failure" role="alert">
          <p className="run-failure__title">The run failed after step {formatCount(run.step)}</p>
          <p>{run.error.message}</p>
          {run.error.hint ? <p className="run-failure__hint">{run.error.hint}</p> : null}
          <p className="run-failure__footer">
            <code>{run.error.code}</code> Its metrics up to then are kept below
            {run.kind === "gpt2_lora" || run.archived || lastCheckpoint === undefined ? "."
              : offlinePlace !== null ? `. Once ${offlinePlace} is connected again it can carry on from its checkpoint at step ${formatCount(lastCheckpoint)}.`
              : `, and it can carry on from its checkpoint at step ${formatCount(lastCheckpoint)}.`}
          </p>
        </div>
      ) : null}
      {run.status === "stopped" && run.error && !stoppedByLab(run) ? (
        <p className="run-header__note">
          It failed earlier, after step {formatCount(run.step)}: {run.error.message} It was then stopped while it waited in the queue to carry on.
        </p>
      ) : null}
      {stoppedByLab(run) && run.error ? (
        <div className="run-failure" role="alert">
          <p className="run-failure__title">The lab stopped the run after step {formatCount(run.step)}</p>
          <p>{run.error.message}</p>
          {run.error.hint ? <p className="run-failure__hint">{run.error.hint}</p> : null}
          {run.error.code === "disk_low" ? <StorageLink /> : null}
          {run.error.detail ? <p className="run-failure__hint">What failed: {run.error.detail}</p> : null}
          <p className="run-failure__footer">
            <code>{run.error.code}</code>
          </p>
        </div>
      ) : null}
      {active && run.warning ? (
        <div className="run-warning" role="status">
          <p className="run-warning__title">{run.warning.code === "disk_low" ? "The disk is running low" : "Something to know"}</p>
          <p>{run.warning.message}</p>
          {run.warning.hint ? <p className="run-failure__hint">{run.warning.hint}</p> : null}
          {run.warning.code === "disk_low" ? <StorageLink /> : null}
        </div>
      ) : null}
      {canContinue && privateContinue && <p className="note" id={`run-private-${run.id}`}>{privateContinue.message}</p>}
      <div className="run-header__controls">
        {run.status === "running" && !stopAsked ? <Explained action="runs.run.pause">
          {control => <button {...control} {...props("pause")}>Pause</button>}
        </Explained> : null}
        {run.status === "paused" ? <Explained action="runs.run.resume">
          {control => <button {...control} {...props("resume", true)}>Resume</button>}
        </Explained> : null}
        {run.status === "running" || run.status === "paused" || queued ? <Explained action="runs.run.stop">
          {control => <button {...control} {...props("stop")}>Stop</button>}
        </Explained> : null}
        {canContinue && privateContinue && <Explained id="runs.run.confirm_private">
          {control => <label className="choice"><input {...control} type="checkbox" checked={confirmed}
            aria-describedby={`run-private-${run.id} ${control["aria-describedby"]}`}
            onChange={event => setConfirmed(event.target.checked)} />Confirm continuing with private training data</label>}
        </Explained>}
        {canContinue ? <Explained action="runs.run.continue">
          {control => <button {...control} {...props("continue", true)}>
            {lastCheckpoint !== undefined ? `Continue from step ${lastCheckpoint}` : "Start again from step 0"}
          </button>}
        </Explained> : null}
      </div>
      {action.isError ? (
        <div className="run-header__refusal">
          <ErrorState error={action.error} />
        </div>
      ) : null}
      {run.kind === "gpt" && run.status === "failed" && run.error?.code === "loss_not_finite" ? (
        <p className="run-header__note">
          Carrying on takes the same batches again with the same settings, so it would most likely break down at the same step.{" "}
          <Link to={retryAddress(run, rateMinimum)}>
            {retry?.atMinimum ? "Start a new run with the lowest learning rate the form allows" : "Start a new run with a tenth of the learning rate"}
          </Link>
          , or raise the warm-up steps.
        </p>
      ) : null}
      {!run.archived && (run.status === "stopped" || run.status === "interrupted") ? (
        <p className="run-header__note">
          {run.status === "stopped" ? "Stopped" : "Cut off when the lab stopped"} at step {formatCount(run.step)}.{" "}
          {run.kind === "gpt2_lora" ? "Continue requires a verified saved state and current access. Open GPT-2 fine-tuning to check them." : lastCheckpoint !== undefined
            ? `${offlinePlace !== null ? `Once ${offlinePlace} is connected again it` : "It"} can carry on from its checkpoint at step ${formatCount(lastCheckpoint)}; the steps after it are taken again.`
            : "It has no checkpoint yet, so carrying on starts again from step 0."}
        </p>
      ) : null}
    </section>
  );
}

/** Where the space a low disk needs can be freed: Storage lists every run and saved step with its size. */
function StorageLink() {
  return <p className="run-failure__hint"><Link to="/storage">Open Storage</Link> to see what each run and saved step takes up, and delete what you no longer need.</p>;
}
