/**
 * A run's hardware readings, kept live: `/api/runs/{id}/hardware` is loaded once,
 * then each `run.hardware` event for the run (one every two seconds) is appended to
 * the cached copy under `["runs", id, "hardware"]`. The events never invalidate
 * queries; a change of status (the run carried on, say) refetches the whole thing,
 * through the `["runs"]` prefix.
 *
 * Readings are merged by time: one already held (it came in the fetch and as an
 * event) is not added twice. A reading at a lower step than the last one held is a
 * run carried on from a checkpoint, and the readings after that step go, as the
 * server's own rewind drops them. Readings heard while a fetch is on its way are kept
 * aside and merged into its answer, as the metrics do.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { HardwareSummary, LabEvent, RunHardwareRow, RunStepRow } from "../../api/types";
import { runPath } from "./queries";

export function hardwareKey(id: string) {
  return ["runs", id, "hardware"] as const;
}

/** `rows` with `incoming` merged in (see the module comment); `rows` itself if nothing changes. */
export function mergeHardware(rows: RunHardwareRow[], incoming: RunHardwareRow[]): RunHardwareRow[] {
  let merged = rows;
  for (const row of incoming) {
    let last = merged[merged.length - 1];
    if (last !== undefined && row.step < last.step) {
      // Carried on from an earlier checkpoint: the readings after it are redone.
      merged = merged.filter((kept) => kept.step <= row.step);
      last = merged[merged.length - 1];
    }
    if (last !== undefined && row.t <= last.t) continue; // held already
    merged = [...merged, row];
  }
  return merged;
}

/** Per run, the readings heard while each of its fetches is on its way. */
const duringFetch = new Map<string, Set<RunHardwareRow[]>>();

export function runHardwareQuery(id: string) {
  return {
    queryKey: hardwareKey(id),
    queryFn: async ({ signal }: { signal: AbortSignal }): Promise<RunHardwareRow[]> => {
      const heard: RunHardwareRow[] = [];
      let fetches = duringFetch.get(id);
      if (!fetches) {
        fetches = new Set();
        duringFetch.set(id, fetches);
      }
      fetches.add(heard);
      try {
        const fetched = await api.get<RunHardwareRow[]>(`${runPath(id)}/hardware`, { signal });
        return mergeHardware(fetched, heard);
      } finally {
        fetches.delete(heard);
        if (fetches.size === 0) duringFetch.delete(id);
      }
    },
  };
}

/** The run's hardware readings, live. */
export function useRunHardware(id: string) {
  const client = useQueryClient();
  const query = useQuery(runHardwareQuery(id));
  useLiveEvents((event: LabEvent) => {
    if (event.type !== "run.hardware" || event.run_id !== id) return;
    for (const heard of duringFetch.get(id) ?? []) heard.push(event);
    // Before the first answer there is nothing to append to; the fetch has kept it aside.
    client.setQueryData<RunHardwareRow[]>(hardwareKey(id), (rows) => (rows ? mergeHardware(rows, [event]) : rows));
  });
  return query;
}

/**
 * The summary figures while a run trains, from the readings and steps so far, the
 * way the server works them out when the run ends (`hardware.summarise`). Null where
 * nothing was read.
 */
export function summariseSoFar(rows: RunHardwareRow[], steps: RunStepRow[], device: string): HardwareSummary {
  let peakRss: number | null = null;
  let peakGpu: number | null = null;
  for (const row of rows) {
    if (row.rss_bytes !== null && (peakRss === null || row.rss_bytes > peakRss)) peakRss = row.rss_bytes;
    const gpu = row.gpu?.allocated_bytes ?? null;
    if (gpu !== null && (peakGpu === null || gpu > peakGpu)) peakGpu = gpu;
  }
  // All the tokens over all the step time: every step has the same batch, so the
  // step count over the sum of each step's seconds per token.
  let secondsPerToken = 0;
  let counted = 0;
  for (const row of steps) {
    if (row.tokens_per_s > 0) {
      secondsPerToken += 1 / row.tokens_per_s;
      counted += 1;
    }
  }
  const first = rows[0];
  const last = rows[rows.length - 1];
  return {
    peak_rss_bytes: peakRss,
    peak_gpu_bytes: peakGpu,
    mean_tokens_per_s: counted > 0 ? counted / secondsPerToken : null,
    duration_s: first && last ? last.t - first.t : 0,
    device,
  };
}
