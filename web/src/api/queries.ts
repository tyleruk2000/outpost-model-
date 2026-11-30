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

/** Saved headers only. Interrupted weight operations stay pending until ordinary Runs recovery. */
export const readOnlyRunsQuery = {
  queryKey: ["runs", "read-only-catalogue"] as const,
  queryFn: ({ signal }: Signal) => api.get<RunInfo[]>("/api/runs?read_only=true", { signal }),
};

/**
 * The run training now (or paused part-way), if any: only one trains at a time. With
 * none, the next in the queue. The list is newest first, so a run queued behind the
 * one training comes before it; the training one is still the one named.
 */
export function activeRun(runs: RunInfo[] | undefined): RunInfo | undefined {
  return (
    runs?.find((run) => run.status === "running" || run.status === "paused") ??
    runs?.filter((run) => run.status === "queued").sort((a, b) => (a.queue_position ?? Infinity) - (b.queue_position ?? Infinity))[0]
  );
}
