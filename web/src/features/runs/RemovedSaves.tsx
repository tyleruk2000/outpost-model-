/**
 * Saves a run recorded making whose files are gone: deleted through the shared
 * preview, removed by checkpoint retention, or taken away by hand. The run's own
 * records (`GET /api/runs/{id}/metrics`, `saved`) name them; nothing about their
 * contents is shown, since the file is what held it.
 */

import { useQuery } from "@tanstack/react-query";
import type { RunInfo, RunMetrics } from "../../api/types";
import { removedSaves, removedSentence } from "../microscope/timeline/savedFrames";
import { runMetricsQuery } from "./metrics";

type RunSaves = Pick<RunInfo, "id" | "checkpoints" | "steps_available" | "archived" | "kind">;

/** The removed saves of `run` given its records; none for an archived or non-GPT run. */
export function removedFor(run: RunSaves, saved: RunMetrics["saved"]): number[] {
  if (run.kind !== "gpt" || run.archived) return [];
  return removedSaves(saved, run.steps_available?.length ? run.steps_available : run.checkpoints);
}

/**
 * The checkpoints `run` recorded saving that have no save at their step now: the rows
 * the run page's checkpoint table adds. A deleted snapshot was never a checkpoint, so
 * it is named on the timeline and the step slider instead.
 */
export function removedCheckpointsFor(run: RunSaves, saved: RunMetrics["saved"]): number[] {
  return saved ? removedFor(run, { checkpoints: saved.checkpoints, snapshots: [] }) : [];
}

/** The removed saves of `run`, read when `enabled`; none while its records load or cannot be read. */
export function useRemovedSaves(run: RunSaves, enabled = true): number[] {
  const metrics = useQuery({ ...runMetricsQuery(run.id), enabled: enabled && run.kind === "gpt" && !run.archived });
  return removedFor(run, metrics.data?.saved);
}

export function RemovedSavesNote({ steps }: { steps: readonly number[] }) {
  return steps.length ? <p className="note">{removedSentence(steps)}</p> : null;
}
