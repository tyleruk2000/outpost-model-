import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef } from "react";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { RunPhaseRow, TrainingPhase } from "../../api/types";
import { runPath } from "../../api/runQueries";

export const phases: { key: TrainingPhase; label: string; meaning: string; colour: string }[] = [
  { key: "data", label: "Preparing the batch", meaning: "Choose windows of text, read their token numbers and assemble the inputs and next-token targets.", colour: "var(--series-1)" },
  { key: "transfer", label: "Moving to the device", meaning: "Make both arrays available to the processor doing the training. On the CPU they may already be there.", colour: "var(--series-2)" },
  { key: "forward", label: "Making predictions", meaning: "Run the model forward to predict the next tokens and measure its error.", colour: "var(--series-3)" },
  { key: "backward", label: "Finding gradients", meaning: "Work backwards from the error to find how each weight affects it.", colour: "var(--series-4)" },
  { key: "optimiser", label: "Updating weights", meaning: "Limit large gradients and let the optimiser adjust the weights for the next batch.", colour: "var(--series-5)" },
  { key: "weight_measurement", label: "Measuring weight movement", meaning: "Copy the weights before the update and compare them after it. Only on runs that measure weight updates.", colour: "var(--ink-2)" },
  { key: "evaluation", label: "Evaluating progress", meaning: "Measure errors on training and held-back text, write a sample and inspect the weights.", colour: "var(--series-6)" },
  { key: "checkpoint", label: "Saving checkpoints", meaning: "Write the weights and everything needed to continue training, then record the save.", colour: "var(--series-7)" },
  { key: "snapshot", label: "Saving snapshots", meaning: "Write the weights for inspection and record the save.", colour: "var(--series-8)" },
  { key: "other", label: "Other step work", meaning: "The remaining active time, including reporting results, clearing gradients and timing overhead.", colour: "var(--ink-3)" },
];

function append(rows: RunPhaseRow[], row: RunPhaseRow) {
  const last = rows[rows.length - 1];
  if (!last || row.start_step > last.step) return [...rows, row];
  if (rows.some(existing => existing.session === row.session && existing.step === row.step)) return rows;
  // A resumed run may replace intervals after its last saved checkpoint.
  return [...rows.filter(existing => existing.step < row.start_step), row];
}

export function usePhases(id: string) {
  const client = useQueryClient();
  const queryKey = ["runs", id, "phases"];
  const fetching = useRef(new Set<RunPhaseRow[]>());
  const query = useQuery({
    queryKey,
    queryFn: async ({ signal }) => {
      const heard: RunPhaseRow[] = [];
      fetching.current.add(heard);
      try {
        const rows = await api.get<RunPhaseRow[]>(`${runPath(id)}/phases`, { signal });
        return heard.reduce(append, rows);
      } finally {
        fetching.current.delete(heard);
      }
    },
  });
  useLiveEvents(event => {
    if (event.type !== "run.phases" || event.run_id !== id) return;
    for (const heard of fetching.current) heard.push(event);
    client.setQueryData<RunPhaseRow[]>(queryKey, rows => rows && append(rows, event));
  }, { onResync: () => void query.refetch() });
  return query;
}

/** The steps whose intervals recorded the weight measurement as its own phase: none, all or some. */
export interface MeasurementCoverage {
  steps: number;
  /** The first and last step of those intervals, or null when none recorded it. */
  first: number | null;
  last: number | null;
}

/**
 * Add durations before dividing by the total number of completed steps. Intervals written
 * before the weight measurement had its own phase lack its key (their optimiser phase holds
 * it): it is added only over the intervals that have it, whose steps `measurement` gives.
 */
export function totalPhases(rows: RunPhaseRow[]) {
  const seconds = Object.fromEntries(phases.map(phase => [phase.key, 0])) as Record<TrainingPhase, number>;
  let elapsed = 0, steps = 0, bytes = 0;
  const measurement: MeasurementCoverage = { steps: 0, first: null, last: null };
  for (const row of rows) {
    for (const { key } of phases) {
      const value = row.seconds[key];
      if (value !== undefined) seconds[key] += value;
    }
    if (row.seconds.weight_measurement !== undefined) {
      measurement.steps += row.steps;
      measurement.first = Math.min(measurement.first ?? row.start_step, row.start_step);
      measurement.last = Math.max(measurement.last ?? row.step, row.step);
    }
    elapsed += row.elapsed_s;
    steps += row.steps;
    bytes += row.logical_bytes;
  }
  return { seconds, elapsed, steps, bytes, measurement };
}

export type PhaseTotal = ReturnType<typeof totalPhases>;
