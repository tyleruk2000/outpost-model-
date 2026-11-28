/**
 * Queries more than one screen needs. Keys start with the feature name, so a live
 * event can refresh a whole feature by prefix (see `events.ts`).
 */

import { api } from "./client";
import type { RunInfo, SystemInfo } from "./types";

type Signal = { signal: AbortSignal };

export const systemQuery = {
  queryKey: ["system"] as const,
  queryFn: ({ signal }: Signal) => api.get<SystemInfo>("/api/system", { signal }),
  staleTime: Infinity,
};

/** Every run, newest first. `["runs"]` is also the prefix of every run query. */
export const runsQuery = {
  queryKey: ["runs"] as const,
  queryFn: ({ signal }: Signal) => api.get<RunInfo[]>("/api/runs", { signal }),
};

/** The run training now (or paused part-way), if any: only one trains at a time. */
export function activeRun(runs: RunInfo[] | undefined): RunInfo | undefined {
  return runs?.find((run) => run.status === "running" || run.status === "paused" || run.status === "queued");
}
