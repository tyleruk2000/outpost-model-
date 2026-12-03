import type { RunInfo } from "../../api/types";
import { formatCount } from "../../components/format";

export function provesFinishedSave(run: RunInfo, step: number): boolean {
  return step > 0 && run.status === "finished" && step === run.step && step === run.total_steps && run.checkpoints.includes(step);
}

export function stepTitle(run: RunInfo, step: number): string {
  const label = `saved step ${formatCount(step)}`;
  if (step === 0) return run.config.native_fine_tuning
    ? `Before this run’s updates — ${label}` : `Before training — ${label}`;
  if (provesFinishedSave(run, step)) return `Finished model — ${label}`;
  return `Saved step ${formatCount(step)}`;
}
