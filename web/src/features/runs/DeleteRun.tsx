/**
 * Deleting a run, or only its snapshots, on the run's page. Each asks first, naming
 * exactly what goes and how large the files are, and acts only when the server has
 * confirmed: nothing changes on screen before. The server refuses while the run
 * trains or waits in the queue (409), and the refusal is shown with its hint.
 *
 * Snapshot sizes are estimated from the model. After deletion the lab can compare
 * the measured file sizes in the run folder before and after.
 *
 * A run that is training or waiting in the queue cannot be deleted: the buttons say
 * so and wait until it is stopped (the server refuses it anyway, and that refusal is
 * still shown should the run start between a click and the request).
 *
 * Focus follows the question: opening it moves focus to its heading; Escape or "Keep
 * it" closes it and returns focus to the button that opened it; after a snapshot
 * delete, focus moves to the line saying what was deleted.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router";
import type { RunInfo } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { archiveOffline } from "../storage/ArchiveNotice";
import { estimateQuery } from "../train/queries";
import { deleteRun, deleteSnapshots, isActive, shortId } from "./queries";

function plural(count: number, one: string, many: string): string {
  return count === 0 ? `no ${many}` : `${formatCount(count)} ${count === 1 ? one : many}`;
}

/**
 * Steps in words: "steps 25, 50 and 75"; a long list by its ends ("between step 10
 * and step 990"), since checkpoint steps among them are not snapshots.
 */
export function describeSteps(steps: number[]): string {
  if (steps.length === 1) return `step ${formatCount(steps[0] as number)}`;
  if (steps.length > 12) return `between step ${formatCount(steps[0] as number)} and step ${formatCount(steps[steps.length - 1] as number)}`;
  const words = steps.map(formatCount);
  return `steps ${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
}

type Asking = "run" | "snapshots" | null;

export function DeleteRun({ run }: { run: RunInfo }) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const [asking, setAsking] = useState<Asking>(null);
  const snapshots = run.snapshots ?? [];
  const runButton = useRef<HTMLButtonElement>(null);
  const snapshotButton = useRef<HTMLButtonElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const doneLine = useRef<HTMLParagraphElement>(null);
  // The size of one snapshot, from the model's size: asked for only when a snapshot delete is being considered.
  const estimate = useQuery({ ...estimateQuery(run.kind, run.config), enabled: asking === "snapshots" });
  const disk = estimate.data?.disk;
  const perSnapshot = disk && disk.snapshots > 0 ? disk.snapshot_bytes / disk.snapshots : null;

  const removeRun = useMutation({
    mutationFn: () => deleteRun(run.id),
    onSuccess: () => {
      // The list changes once the server has confirmed; the run's own page is left first.
      navigate("/runs", { state: { deletedRun: run.id } });
      void client.invalidateQueries({ queryKey: ["runs"], exact: true });
      void client.invalidateQueries({ queryKey: ["runs", "experiments"] });
    },
  });
  // Carries what the run held before, to say what went once the run itself has changed.
  const removeSnapshots = useMutation({
    mutationFn: (_before: { count: number; bytes: number | null }) => deleteSnapshots(run.id),
    onSuccess: (updated) => {
      client.setQueryData(["runs", run.id], updated);
      void client.invalidateQueries({ queryKey: ["runs"], exact: true });
      setAsking(null);
    },
  });

  const busy = removeRun.isPending || removeSnapshots.isPending;
  const active = isActive(run);
  const destination = run.checkpoint_location_connected != null
    ? String(run.config.checkpoint_location_name ?? "the chosen storage location") : null;
  const ask = (what: Asking) => {
    removeRun.reset();
    removeSnapshots.reset();
    setAsking(what);
  };
  /** Close the question and give focus back to the button that opened it. */
  const keep = () => {
    const opener = asking === "snapshots" ? snapshotButton.current : runButton.current;
    setAsking(null);
    opener?.focus();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape" && !busy) {
      event.preventDefault();
      keep();
    }
  };

  // Opening the question moves focus into it, to its heading.
  useEffect(() => {
    if (asking !== null) heading.current?.focus();
  }, [asking]);
  // After a snapshot delete the button that opened the question is gone: focus the line saying what went.
  useEffect(() => {
    if (removeSnapshots.isSuccess) doneLine.current?.focus();
  }, [removeSnapshots.isSuccess]);

  const done = removeSnapshots.data;
  const before = removeSnapshots.variables;
  const decrease = done && before?.bytes != null && typeof done.disk_bytes === "number" ? before.bytes - done.disk_bytes : null;

  return (
    <div className="delete-run">
      <div className="delete-run__buttons">
        {snapshots.length > 0 && !run.archived ? (
          <Explained action="runs.delete.ask_snapshots">
          {control => <button
            {...control}
            ref={snapshotButton}
            type="button"
            className="button"
            disabled={busy || active || archiveOffline(run)}
            aria-describedby={active ? `${control["aria-describedby"]} ${run.id}-delete-why` : control["aria-describedby"]}
            onClick={() => ask("snapshots")}
          >
            Delete the snapshots
          </button>}
          </Explained>
        ) : null}
        <Explained action="runs.delete.ask_run">
        {control => <button
          {...control}
          ref={runButton}
          type="button"
          className="button button--danger"
          disabled={busy || active || archiveOffline(run)}
          aria-describedby={active ? `${control["aria-describedby"]} ${run.id}-delete-why` : control["aria-describedby"]}
          onClick={() => ask("run")}
        >
          Delete this run
        </button>}
        </Explained>
      </div>
      {active ? (
        <p className="delete-run__why" id={`${run.id}-delete-why`}>
          {run.status === "queued"
            ? "This run is waiting in the queue. Stop it to take it out of the queue, then it can be deleted."
            : `This run is ${run.status === "paused" ? "paused" : "training"}, so its files are in use. You can stop it first, then delete it.`}
        </p>
      ) : null}
      {done && asking === null ? (
        <p className="delete-run__done" role="status" tabIndex={-1} ref={doneLine}>
          Deleted {plural(before?.count ?? 0, "snapshot", "snapshots")}.
          {decrease !== null && decrease > 0 ? ` Run files now total ${formatBytes(decrease)} less.` : ""}
        </p>
      ) : null}

      {asking === "run" ? (
        <div className="delete-run__confirm" role="group" aria-labelledby={`${run.id}-delete-title`} onKeyDown={onKeyDown}>
          <h3 className="delete-run__title" id={`${run.id}-delete-title`} tabIndex={-1} ref={heading}>
            Delete this run?
          </h3>
          <p>
            This removes the run's folder, <code>runs/{run.id}/</code> in the data folder{run.archived && " and its saved steps in the archive"}, including{" "}
            {plural(run.checkpoints.length, "checkpoint", "checkpoints")}, {plural(snapshots.length, "snapshot", "snapshots")}, its metrics and samples.{" "}
            {destination && <>The checkpoints and snapshots on <strong>{destination}</strong> are deleted too. </>}
            {typeof run.disk_bytes === "number" ? (
              <>
                File sizes total <strong>{formatBytes(run.disk_bytes)}</strong>{run.archived && " across the data folder and archive, using the last recorded archive size"}.
              </>
            ) : (
              "The total file size is unknown."
            )}{" "}
            It cannot be undone.
          </p>
          {run.experiment ? (
            <p>
              It is the {run.experiment.role} of the experiment “{run.experiment.name}”; the experiment's page will then show only the other run.
            </p>
          ) : null}
          <div className="delete-run__buttons">
            <Explained action="runs.delete.run">
              {control => <button {...control} type="button" className="button button--danger" disabled={busy || active || archiveOffline(run)} onClick={() => removeRun.mutate()}>
                {removeRun.isPending ? "Deleting…" : "Delete the run"}
              </button>}
            </Explained>
            <button type="button" className="button" data-no-explain="disclosure" disabled={busy} onClick={keep}>
              Keep it
            </button>
          </div>
          {removeRun.isError ? <ErrorState error={removeRun.error} /> : null}
        </div>
      ) : null}

      {asking === "snapshots" ? (
        <div className="delete-run__confirm" role="group" aria-labelledby={`${run.id}-delete-title`} onKeyDown={onKeyDown}>
          <h3 className="delete-run__title" id={`${run.id}-delete-title`} tabIndex={-1} ref={heading}>
            Delete the snapshots?
          </h3>
          <p>
            This deletes run {shortId(run.id)}'s {plural(snapshots.length, "snapshot", "snapshots")} ({describeSteps(snapshots)}) and keeps its{" "}
            {plural(run.checkpoints.length, "checkpoint", "checkpoints")}, which can still be explored and carried on from. Those steps can no longer be
            explored. {destination && <>The snapshot files will be removed from <strong>{destination}</strong>. </>}It cannot be undone.
          </p>
          <p>
            {perSnapshot !== null ? (
              <>
                The snapshot files total about <strong>{formatBytes(perSnapshot * snapshots.length)}</strong>, estimated from the model's size ({formatBytes(perSnapshot)} a snapshot).
              </>
            ) : estimate.isPending && estimate.fetchStatus !== "idle" ? (
              "Estimating the snapshot file sizes…"
            ) : (
              <>
                The snapshot file sizes are unknown.
                {typeof run.disk_bytes === "number" ? ` Files in the whole run total ${formatBytes(run.disk_bytes)}.` : ""}
              </>
            )}
          </p>
          <div className="delete-run__buttons">
            <Explained action="runs.delete.snapshots">
              {control => <button {...control} type="button" className="button button--danger" disabled={busy || active || run.archived || archiveOffline(run)} onClick={() => removeSnapshots.mutate({ count: snapshots.length, bytes: run.disk_bytes ?? null })}>
                {removeSnapshots.isPending ? "Deleting…" : `Delete ${plural(snapshots.length, "snapshot", "snapshots")}`}
              </button>}
            </Explained>
            <button type="button" className="button" data-no-explain="disclosure" disabled={busy} onClick={keep}>
              Keep them
            </button>
          </div>
          {removeSnapshots.isError ? <ErrorState error={removeSnapshots.error} /> : null}
        </div>
      ) : null}
    </div>
  );
}
