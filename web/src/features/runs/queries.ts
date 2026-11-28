/**
 * Run queries and actions. Every key starts with "runs", so status changes and
 * checkpoints (which `api/events.ts` turns into a refresh of `["runs"]`) refresh the
 * list, each run and its metrics together.
 */

import { api } from "../../api/client";
import type { RunInfo } from "../../api/types";

type Signal = { signal: AbortSignal };

export function runPath(id: string): string {
  return `/api/runs/${encodeURIComponent(id)}`;
}

export function runQuery(id: string) {
  return {
    queryKey: ["runs", id] as const,
    queryFn: ({ signal }: Signal) => api.get<RunInfo>(runPath(id), { signal }),
  };
}

export type RunAction = "pause" | "resume" | "stop" | "continue";

/** Ask the server to pause, resume, stop or carry on a run; answers with the run as it now is. */
export function runAction(id: string, action: RunAction): Promise<RunInfo> {
  return api.post<RunInfo>(`${runPath(id)}/${action}`);
}

/** The statuses a run can be carried on from (`training/worker.py` `RESUMABLE`). */
export const RESUMABLE = new Set<string>(["interrupted", "stopped", "failed"]);

/** Whether the run is the one training now (or paused part-way). */
export function isActive(run: RunInfo): boolean {
  return run.status === "running" || run.status === "paused" || run.status === "queued";
}

export const RUN_STATUS_LABELS: Record<string, string> = {
  queued: "Starting",
  running: "Running",
  paused: "Paused",
  stopped: "Stopped",
  finished: "Finished",
  failed: "Failed",
  interrupted: "Interrupted",
};

/** A run's short name: the first six characters of its id, as the header shows it. */
export function shortId(id: string): string {
  return id.slice(0, 6);
}

const losses = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

/** A loss to three decimal places: 2.314. */
export function formatLoss(value: number): string {
  return losses.format(value);
}

/** The model's shape in a few words, from a GPT run's settings; empty for a kind without them. */
export function describeShape(config: Record<string, unknown>): string {
  const { n_layer: layers, n_embd: width, block_size: context } = config;
  if (typeof layers !== "number" || typeof width !== "number") return "";
  const shape = `${layers} ${layers === 1 ? "layer" : "layers"} of width ${width}`;
  return typeof context === "number" ? `${shape}, context ${context}` : shape;
}
