import type { RunInfo, RunStepRow } from "../../../api/types";
import { formatValue } from "../../../components/chart";
import { formatCount } from "../../../components/format";
import { formatDuration } from "../../train/estimateHelpers";
import { updateWork } from "./evidence";

export function RecentWork({ run, updates }: { run: RunInfo; updates: RunStepRow[] }) {
  if (run.kind !== "gpt" || run.status !== "running") return null;
  const work = updateWork(updates, run.total_steps);
  if (!work || work.last < run.step) return <p className="run-chart__note">Waiting for recent update timings before estimating the remaining work.</p>;
  return <p className="run-chart__note">
    <strong>{work.seconds < 1 ? "Under 1 second" : formatDuration(work.seconds)} of update work left.</strong>{" "}
    {formatCount(work.remaining)} remaining updates at {formatValue(work.rate)} updates per second
    from steps {formatCount(work.first)}–{formatCount(work.last)}.
    The estimate excludes evaluation, saving and pauses.
  </p>;
}
