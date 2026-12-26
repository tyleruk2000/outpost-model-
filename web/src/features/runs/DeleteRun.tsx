/**
 * Deleting a run, or only its snapshots, on the run's page, through the lab's shared
 * deletion question (components/ConfirmDeletion; server: kinds `run` and `run-snapshots` in
 * `deletion_run_kinds.py`). Each first asks the server what would go: the folder inside the
 * data folder with its files and size measured now, and in words anything outside it (the
 * run's copy in the archive folder, its weights on a named location) with the size the lab
 * recorded for it. Nothing changes until
 * the listed deletion is confirmed, and the server refuses if anything changed since.
 *
 * A run that is training or waiting in the queue cannot be deleted: the buttons say so and
 * wait until it is stopped (the preview and the server refuse it anyway, should the run
 * start between a click and the request).
 *
 * Keyboard (the shared component): opening moves focus to the question; Escape or "Keep it"
 * closes it and returns focus to the button that opened it; an error stays in the question.
 * After a snapshot delete, focus moves to the line saying what went; after a run delete, the
 * run list says which run went and takes focus.
 */

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router";
import type { RunInfo } from "../../api/types";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { archiveOffline } from "../../components/ArchiveNotice";
import { isActive, shortId } from "../../api/runQueries";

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

export function DeleteRun({ run }: { run: RunInfo }) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const snapshots = run.snapshots ?? [];
  // Kept on screen after its deletion, so the line saying what went stays when the run has none left.
  const [snapshotsDeleted, setSnapshotsDeleted] = useState(false);
  const active = isActive(run);
  const held = active || archiveOffline(run);
  const whyId = `${run.id}-delete-why`;
  const describedBy = (base: string | undefined) => active ? `${base ?? ""} ${whyId}`.trim() : base;
  const runRoute = serverDeletion("run", run.id);
  const snapshotRoute = serverDeletion("run-snapshots", run.id);

  return (
    <div className="delete-run">
      {(snapshots.length > 0 && !run.archived) || snapshotsDeleted ? (
        <ConfirmDeletion title="Delete the snapshots?" load={snapshotRoute.load} confirm={snapshotRoute.confirm}
          describe={() => <p>
            This deletes run {shortId(run.id)}'s {plural(snapshots.length, "snapshot", "snapshots")} ({describeSteps(snapshots)}) and the neuron
            indexes built from them, and keeps its {plural(run.checkpoints.length, "checkpoint", "checkpoints")}, which can still be explored and
            carried on from. Those snapshot steps can no longer be explored.
          </p>}
          opener={(open, busy) => snapshots.length === 0 ? null : <Explained action="runs.delete.ask_snapshots">
            {control => <button {...control} type="button" className="button" disabled={busy || held}
              aria-describedby={describedBy(control["aria-describedby"])} onClick={open}>Delete the snapshots</button>}
          </Explained>}
          deleteButton={(remove, disabled, pending) => <Explained action="runs.delete.snapshots">
            {control => <button {...control} type="button" className="button button--danger" disabled={disabled || held} onClick={remove}>
              {pending ? "Deleting…" : `Delete ${plural(snapshots.length, "snapshot", "snapshots")}`}
            </button>}
          </Explained>}
          doneText={(preview, result) => {
            const bytes = (result as { bytes?: number } | undefined)?.bytes ?? preview.bytes;
            return `Deleted ${plural(snapshots.length, "snapshot", "snapshots")}${typeof bytes === "number" && bytes > 0 ? ` (${formatBytes(bytes)})` : ""}.`;
          }}
          onDeleted={() => {
            setSnapshotsDeleted(true);
            void client.invalidateQueries({ queryKey: ["runs", run.id] });
            void client.invalidateQueries({ queryKey: ["runs"], exact: true });
          }} />
      ) : null}
      <ConfirmDeletion title="Delete this run?" load={runRoute.load} confirm={runRoute.confirm}
        describe={() => <>
          <p>
            This removes the run's folder, including {plural(run.checkpoints.length, "checkpoint", "checkpoints")},{" "}
            {plural(snapshots.length, "snapshot", "snapshots")}, its metrics and samples.
          </p>
          {run.experiment ? (
            <p>It is the {run.experiment.role} of the experiment “{run.experiment.name}”; the experiment's page will then show only the other run.</p>
          ) : null}
        </>}
        keeps={<p>The dataset and tokeniser it trained with are kept. A model tree grown from it keeps its own copies.</p>}
        opener={(open, busy) => <Explained action="runs.delete.ask_run">
          {control => <button {...control} type="button" className="button button--danger" disabled={busy || held}
            aria-describedby={describedBy(control["aria-describedby"])} onClick={open}>Delete this run</button>}
        </Explained>}
        deleteButton={(remove, disabled, pending) => <Explained action="runs.delete.run">
          {control => <button {...control} type="button" className="button button--danger" disabled={disabled || held} onClick={remove}>
            {pending ? "Deleting…" : "Delete the run"}
          </button>}
        </Explained>}
        onDeleted={() => {
          // The list changes once the server has confirmed; the run's own page is left first.
          navigate("/runs", { state: { deletedRun: run.id } });
          void client.invalidateQueries({ queryKey: ["runs"], exact: true });
          void client.invalidateQueries({ queryKey: ["runs", "experiments"] });
        }} />
      {active ? (
        <p className="delete-run__why" id={whyId}>
          {run.status === "queued"
            ? "This run is waiting in the queue. Stop it to take it out of the queue, then it can be deleted."
            : `This run is ${run.status === "paused" ? "paused" : "training"}, so its files are in use. You can stop it first, then delete it.`}
        </p>
      ) : null}
    </div>
  );
}
