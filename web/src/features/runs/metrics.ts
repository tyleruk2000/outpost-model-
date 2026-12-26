/**
 * A run's metrics, kept live: `/api/runs/{id}/metrics` is loaded once, then each
 * `run.step` and `run.eval` event for the run is appended to the cached copy under
 * `["runs", id, "metrics"]`. Those events never invalidate queries (they arrive many
 * times a second); a change of status, or the event stream coming back after a
 * drop, refetches the whole thing.
 *
 * Two things keep the cached rows right:
 *
 * - Rows are merged by step number. A step already held is replaced, never added
 *   twice, and a step lower than the last one held drops every row from it on: that
 *   is a run carried on from a checkpoint, taking those steps again.
 * - A row that arrives while a fetch is on its way may or may not be in the answer,
 *   and setting the answer would lose it. So rows heard during a fetch are kept
 *   aside and merged into its answer.
 *
 * Events can come in faster than the screen can usefully redraw, so they are
 * gathered and written to the cache a few times a second.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { LabEvent, RunEvalRow, RunMetrics, RunStepRow } from "../../api/types";
import { runPath } from "../../api/runQueries";

/** How often gathered events are written to the cache. */
export const FLUSH_MS = 150;

/** `rows` with `incoming` merged in by step (see the module comment); `rows` itself if nothing changes. */
export function mergeRows<R extends { step: number }>(rows: R[], incoming: R[]): R[] {
  if (incoming.length === 0) return rows;
  const merged = rows.slice();
  for (const row of incoming) {
    const last = merged[merged.length - 1];
    if (last === undefined || row.step > last.step) {
      merged.push(row);
      continue;
    }
    // A step held already, or one before it: everything from that step on goes.
    let cut = merged.length;
    while (cut > 0 && (merged[cut - 1] as R).step >= row.step) cut--;
    merged.length = cut;
    merged.push(row);
  }
  return merged;
}

/** `metrics` with new steps and evaluations merged in; each list keeps its identity if it gained nothing. */
export function appendRows(metrics: RunMetrics, steps: RunStepRow[], evals: RunEvalRow[]): RunMetrics {
  if (steps.length === 0 && evals.length === 0) return metrics;
  return { ...metrics, steps: mergeRows(metrics.steps, steps), evals: mergeRows(metrics.evals, evals) };
}

interface Gathered {
  steps: RunStepRow[];
  evals: RunEvalRow[];
}

/** Per run, the rows heard while each of its fetches is on its way. */
const duringFetch = new Map<string, Set<Gathered>>();

export function metricsKey(id: string) {
  return ["runs", id, "metrics"] as const;
}

export function runMetricsQuery(id: string) {
  return {
    queryKey: metricsKey(id),
    queryFn: async ({ signal }: { signal: AbortSignal }): Promise<RunMetrics> => {
      const heard: Gathered = { steps: [], evals: [] };
      let fetches = duringFetch.get(id);
      if (!fetches) {
        fetches = new Set();
        duringFetch.set(id, fetches);
      }
      fetches.add(heard);
      try {
        const fetched = await api.get<RunMetrics>(`${runPath(id)}/metrics`, { signal });
        return appendRows(fetched, heard.steps, heard.evals);
      } finally {
        fetches.delete(heard);
        if (fetches.size === 0) duringFetch.delete(id);
      }
    },
  };
}

/**
 * The run's metrics, live. Every component showing them can call this; rows merged
 * twice come out once.
 */
export function useRunMetrics(id: string) {
  const client = useQueryClient();
  const query = useQuery(runMetricsQuery(id));
  const pending = useRef<Gathered>({ steps: [], evals: [] });
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(
    () => () => {
      if (timer.current !== null) clearTimeout(timer.current);
      timer.current = null;
    },
    [],
  );

  const flush = () => {
    timer.current = null;
    const { steps, evals } = pending.current;
    pending.current = { steps: [], evals: [] };
    // Before the first answer there is nothing to append to; the fetch on its way
    // has kept these rows aside.
    client.setQueryData<RunMetrics>(metricsKey(id), (metrics) => (metrics ? appendRows(metrics, steps, evals) : metrics));
  };

  useLiveEvents(
    (event: LabEvent) => {
      if (!("run_id" in event) || event.run_id !== id) return;
      if (event.type === "run.step" || event.type === "run.eval") {
        const list = event.type === "run.step" ? "steps" : "evals";
        for (const heard of duringFetch.get(id) ?? []) (heard[list] as (typeof event)[]).push(event);
        (pending.current[list] as (typeof event)[]).push(event);
        if (timer.current === null) timer.current = setTimeout(flush, FLUSH_MS);
      } else if (event.type === "run.status") {
        // Carrying on rewinds the rows on the server; a finished run's are final.
        void client.invalidateQueries({ queryKey: ["runs", id] });
      }
    },
    { onResync: () => void client.invalidateQueries({ queryKey: ["runs", id] }) },
  );

  return query;
}
