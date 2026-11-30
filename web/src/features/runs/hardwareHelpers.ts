/**
 * A run's hardware readings, kept live: `/api/runs/{id}/hardware` is loaded once,
 * then each `run.hardware` event for the run (one every two seconds) is appended to
 * the cached copy under `["runs", id, "hardware"]`. The events never invalidate
 * queries; a change of status (the run carried on, say) refetches the whole thing,
 * through the `["runs"]` prefix.
 *
 * A reading already held (it came in the fetch and as an event) is known by its step
 * and time together, and is not added twice; the wall-clock time alone is not
 * trusted to rise (the clock can be set back). A reading at a lower step than the
 * last one held is a run carried on from a checkpoint, and the readings after that
 * step go, as the server's own rewind drops them. Readings heard while a fetch is on its way are kept
 * aside and merged into its answer, as the metrics do.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { HardwareSummary, LabEvent, RunHardwareRow, RunStepRow } from "../../api/types";
import { runPath } from "./queries";

const DEVICE_NAMES: Record<string, string> = { cpu: "the CPU", mps: "Apple's GPU (mps)", cuda: "an NVIDIA GPU (cuda)" };

export function trainingDeviceName(device: string): string {
  return DEVICE_NAMES[device] ?? device;
}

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
    let held = false;
    for (let index = merged.length - 1; index >= 0 && (merged[index] as RunHardwareRow).step >= row.step; index--) {
      const kept = merged[index] as RunHardwareRow;
      if (kept.step === row.step && kept.t === row.t) {
        held = true;
        break;
      }
    }
    if (!held) merged = [...merged, row];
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

/** The longest gap between two readings counted as training time: a few sample intervals. */
const MAX_GAP_S = 6;

/**
 * Seconds spent training: the earlier sessions' time as the server kept it
 * (`earlierSeconds`, from the summary it wrote when the run last ended, which took in
 * up to `countedSession`), plus the current session's, from the latest reading's
 * `elapsed_s`. Just after a carry-on, before the new session's first reading, the
 * latest reading is from the session already counted, and adds nothing. Readings
 * from before `elapsed_s` was recorded fall back to adding the gaps between
 * readings, each at most `MAX_GAP_S`, so time a run sat stopped is never counted.
 */
export function trainingSeconds(rows: RunHardwareRow[], earlierSeconds: number, countedSession: string | null = null): number {
  const last = rows[rows.length - 1];
  if (last === undefined) return earlierSeconds;
  if (last.elapsed_s !== undefined) {
    const counted = last.session !== undefined && last.session === countedSession;
    return earlierSeconds + (counted ? 0 : last.elapsed_s);
  }
  let total = 0;
  for (let index = 1; index < rows.length; index++) {
    const gap = (rows[index] as RunHardwareRow).t - (rows[index - 1] as RunHardwareRow).t;
    if (gap > 0) total += Math.min(gap, MAX_GAP_S);
  }
  return total;
}

/**
 * The summary figures while a run trains, from the readings and steps so far, the
 * way the server works them out when the run ends (`hardware.summarise`). Null where
 * nothing was read. `earlierSeconds` is the time of the run's earlier sessions.
 */
export function summariseSoFar(
  rows: RunHardwareRow[],
  steps: RunStepRow[],
  device: string,
  earlierSeconds = 0,
  countedSession: string | null = null,
): HardwareSummary {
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
  return {
    peak_rss_bytes: peakRss,
    peak_gpu_bytes: peakGpu,
    mean_tokens_per_s: counted > 0 ? counted / secondsPerToken : null,
    duration_s: trainingSeconds(rows, earlierSeconds, countedSession),
    device,
  };
}
