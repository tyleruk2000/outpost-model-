/**
 * Deleting a run, or only its snapshots, on the run's page. Each asks first, naming
 * exactly what goes and how much disk it frees, and acts only when the server has
 * confirmed: nothing changes on screen before. The server refuses while the run
 * trains or waits in the queue (409), and the refusal is shown with its hint.
 *
 * What a snapshot delete frees is worked out from the model's size (the kind's own
 * disk estimate for one snapshot, times the snapshots there are); once done, what it
 * freed is the run's folder before less after, as the server measured them.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router";
import type { RunInfo } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import { ErrorState } from "../../components/StateViews";
import { estimateQuery } from "../train/queries";
import { deleteRun, deleteSnapshots, shortId } from "./queries";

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
  // The size of one snapshot, from the model's size: asked for only when a snapshot delete is being considered.
  const estimate = useQuery({ ...estimateQuery(run.kind, run.config), enabled: asking === "snapshots" });
  const disk = estimate.data?.disk;
  const perSnapshot = disk && disk.snapshots > 0 ? disk.snapshot_bytes / disk.snapshots : null;

  const removeRun = useMutation({
    mutationFn: () => deleteRun(run.id),
    onSuccess: () => {
      // The list changes once the server has confirmed; the run's own page is left first.
      navigate("/runs");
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
  const ask = (what: Asking) => {
    removeRun.reset();
    removeSnapshots.reset();
    setAsking(what);
  };

  const done = removeSnapshots.data;
  const before = removeSnapshots.variables;
  const freed = done && before?.bytes != null && typeof done.disk_bytes === "number" ? before.bytes - done.disk_bytes : null;

  return (
    <div className="delete-run">
      <div className="delete-run__buttons">
        {snapshots.length > 0 ? (
          <button type="button" className="button" disabled={busy} onClick={() => ask("snapshots")}>
            Delete the snapshots
          </button>
        ) : null}
        <button type="button" className="button button--danger" disabled={busy} onClick={() => ask("run")}>
          Delete this run
        </button>
      </div>
      {done && asking === null ? (
        <p className="delete-run__done" role="status">
          Deleted {plural(before?.count ?? 0, "snapshot", "snapshots")}
          {freed !== null && freed > 0 ? `, freeing ${formatBytes(freed)}` : ""}.
        </p>
      ) : null}

      {asking === "run" ? (
        <div className="delete-run__confirm" role="group" aria-label="Delete this run?">
          <p className="delete-run__title">Delete this run?</p>
          <p>
            This removes the run's folder, <code>runs/{run.id}/</code> in the data folder, and everything in it:{" "}
            {plural(run.checkpoints.length, "checkpoint", "checkpoints")}, {plural(snapshots.length, "snapshot", "snapshots")}, its metrics and samples.{" "}
            {typeof run.disk_bytes === "number" ? (
              <>
                That frees <strong>{formatBytes(run.disk_bytes)}</strong>.
              </>
            ) : (
              "How much that frees was not measured."
            )}{" "}
            It cannot be undone.
          </p>
          {run.experiment ? (
            <p>
              It is the {run.experiment.role} of the experiment “{run.experiment.name}”; the experiment's page will then show only the other run.
            </p>
          ) : null}
          <div className="delete-run__buttons">
            <button type="button" className="button button--danger" disabled={busy} onClick={() => removeRun.mutate()}>
              {removeRun.isPending ? "Deleting…" : "Delete the run"}
            </button>
            <button type="button" className="button" disabled={busy} onClick={() => ask(null)}>
              Keep it
            </button>
          </div>
          {removeRun.isError ? <ErrorState error={removeRun.error} /> : null}
        </div>
      ) : null}

      {asking === "snapshots" ? (
        <div className="delete-run__confirm" role="group" aria-label="Delete the snapshots?">
          <p className="delete-run__title">Delete the snapshots?</p>
          <p>
            This deletes run {shortId(run.id)}'s {plural(snapshots.length, "snapshot", "snapshots")} ({describeSteps(snapshots)}) and keeps its{" "}
            {plural(run.checkpoints.length, "checkpoint", "checkpoints")}, which can still be explored and carried on from. Those steps can no longer be
            explored. It cannot be undone.
          </p>
          <p>
            {perSnapshot !== null ? (
              <>
                It frees about <strong>{formatBytes(perSnapshot * snapshots.length)}</strong>, from the model's size ({formatBytes(perSnapshot)} a snapshot).
              </>
            ) : estimate.isPending && estimate.fetchStatus !== "idle" ? (
              "Working out how much it frees…"
            ) : (
              <>
                How much it frees is not known beforehand
                {typeof run.disk_bytes === "number" ? `; the whole run takes ${formatBytes(run.disk_bytes)}` : ""}.
              </>
            )}
          </p>
          <div className="delete-run__buttons">
            <button type="button" className="button button--danger" disabled={busy} onClick={() => removeSnapshots.mutate({ count: snapshots.length, bytes: run.disk_bytes ?? null })}>
              {removeSnapshots.isPending ? "Deleting…" : `Delete ${plural(snapshots.length, "snapshot", "snapshots")}`}
            </button>
            <button type="button" className="button" disabled={busy} onClick={() => ask(null)}>
              Keep them
            </button>
          </div>
          {removeSnapshots.isError ? <ErrorState error={removeSnapshots.error} /> : null}
        </div>
      ) : null}
    </div>
  );
}
