/**
 * Run queries and actions. Every key starts with "runs", so status changes and
 * checkpoints (which `api/events.ts` turns into a refresh of `["runs"]`) refresh the
 * list, each run and its metrics together.
 */

import { api } from "../../api/client";
import type { ExperimentRecord, RunInfo, RunLosses } from "../../api/types";
import { shortId as shortIdOf } from "../../components/recordNames";

type Signal = { signal: AbortSignal };

export function runPath(id: string): string {
  return `/api/runs/${encodeURIComponent(id)}`;
}

/** The Compare view of these runs, in this order. */
export function comparePath(ids: string[]): string {
  return `/runs/compare?ids=${ids.map(encodeURIComponent).join(",")}`;
}

export function runQuery(id: string) {
  return {
    queryKey: ["runs", id] as const,
    queryFn: ({ signal }: Signal) => api.get<RunInfo>(runPath(id), { signal }),
  };
}

/**
 * The run's losses alone (`/losses`, never the much larger `/metrics`), for comparing
 * runs. Live rows are appended by the compare view; a change of status refetches it.
 */
export function lossesQuery(id: string) {
  return {
    queryKey: ["runs", id, "losses"] as const,
    queryFn: ({ signal }: Signal) => api.get<RunLosses>(`${runPath(id)}/losses`, { signal }),
  };
}

/** A guided experiment's record and the runs of it that still exist. Under `["runs"]`, so a run's change of status refreshes it. */
export function experimentQuery(id: string) {
  return {
    queryKey: ["runs", "experiments", id] as const,
    queryFn: ({ signal }: Signal) => api.get<ExperimentRecord>(`/api/experiments/${encodeURIComponent(id)}`, { signal }),
  };
}

export type RunAction = "pause" | "resume" | "stop" | "continue";

/** Shared so that views opening saved weights can wait for a run action. */
export function runActionKey(id: string) {
  return ["runs", id, "action"] as const;
}

/** Ask the server to pause, resume, stop or carry on a run; answers with the run as it now is. */
export function runAction(id: string, action: RunAction, confirmPrivate = false): Promise<RunInfo> {
  if (action === "continue" && confirmPrivate)
    return api.post<RunInfo>(runPath(id) + "/continue", { confirm_private: true });
  return api.post<RunInfo>(`${runPath(id)}/${action}`);
}

/** The statuses a run can be carried on from (`training/worker.py` `RESUMABLE`). */
export const RESUMABLE = new Set<string>(["interrupted", "stopped", "failed"]);

/** Whether the run is the one training now (or paused part-way). */
export function isActive(run: RunInfo): boolean {
  return run.status === "running" || run.status === "paused" || run.status === "queued";
}

/**
 * Whether the lab itself stopped the run: only for low disk (`disk_low`, worker.py
 * `_stop_for_low_disk` and `_low_disk_error`). A stopped run can carry another error: a
 * failed run carried on keeps its failure while it waits in the queue, and keeps it if
 * the person stops it there (worker.py `stop`).
 */
export function stoppedByLab(run: RunInfo): boolean {
  return run.status === "stopped" && run.error?.code === "disk_low";
}

export const RUN_STATUS_LABELS: Record<string, string> = {
  queued: "Queued",
  running: "Running",
  paused: "Paused",
  stopped: "Stopped",
  finished: "Finished",
  failed: "Failed",
  interrupted: "Interrupted",
};

/** A run's short name: the first six characters of its id, as the header shows it. */
export function shortId(id: string): string {
  return shortIdOf(id, "run");
}

const losses = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

/** A loss to three decimal places: 2.314. From a million up, in powers of ten (1.000e+300):
 * a machine may report any finite number, and one written out in full widens the page. */
export function formatLoss(value: number): string {
  return Number.isFinite(value) && Math.abs(value) >= 1e6 ? value.toExponential(3) : losses.format(value);
}

/**
 * The name of the dataset a run trained on, from the record the server keeps in its
 * config (`datasets/provenance.py` `trained_on`); null for a run made before that
 * record, or a kind without it.
 */
export function trainedOnName(config: Record<string, unknown>): string | null {
  const record = config.trained_on;
  if (typeof record !== "object" || record === null) return null;
  const name = (record as { dataset_name?: unknown }).dataset_name;
  return typeof name === "string" && name.trim() !== "" ? name : null;
}

/** The model's shape in a few words, from a GPT run's settings; empty for a kind without them. */
export function describeShape(config: Record<string, unknown>): string {
  const { n_layer: layers, n_embd: width, block_size: context } = config;
  if (typeof layers !== "number" || typeof width !== "number") return "";
  const shape = `${layers} ${layers === 1 ? "layer" : "layers"} of width ${width}`;
  return typeof context === "number" ? `${shape}, context ${context}` : shape;
}
