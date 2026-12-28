/**
 * A GPT run's training loop as a process flow (lab-e5i phase 7), drawn by `trainingFlow` from
 * the run, its metrics and its phase timings. It takes the run page's metrics as they are (the
 * page gathers live rows and redraws every 150 ms, `metrics.ts` FLUSH_MS) and the phase
 * timings from the same query "Where the time goes" uses, so it adds no request and no
 * redraw of its own.
 */
import { useMemo, useState } from "react";
import type { RunInfo, RunMetrics } from "../../api/types";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { phases, usePhases } from "./phaseTimings";
import { trainingFlow, type TrainingRecord } from "./trainingFlow";
import { isTrainingLesson } from "./trainingLessonModel";

const MEANING = Object.fromEntries(phases.map(p => [p.key, p.meaning])) as Record<string, string>;
const list = (steps: number[]) => steps.length > 12 ? `${steps.slice(0, 6).join(", ")}, … ${steps.slice(-3).join(", ")}` : steps.join(", ");

function Detail({ id, record }: { id: string; record: TrainingRecord }) {
  const saved = record.saved ?? { checkpoints: record.run.checkpoints, snapshots: record.run.snapshots ?? [] };
  const words = id === "initial" ? "Writes a checkpoint of the weights before the first update: step 0."
    : id === "end" ? (record.run.error?.hint ?? "How the run left the loop, from its status.")
    : MEANING[id] ?? "";
  const at = id === "evaluation" ? record.evals.map(row => row.step).filter(step => step > 0) : id === "checkpoint" ? saved.checkpoints.filter(s => s > 0)
    : id === "snapshot" ? saved.snapshots : id === "initial" ? saved.checkpoints.filter(s => s === 0) : [];
  return <>
    <p className="run-chart__note">{words}</p>
    {at.length > 0 && <p className="run-chart__note">At {at.length === 1 ? "step" : "steps"} {list(at)}.</p>}
    {(id === "checkpoint" || id === "snapshot") && <p className="run-chart__note">Counted from every save the run recorded, including any removed since.</p>}
  </>;
}

const NO_ROWS: TrainingRecord["phases"] = [];
type Props = { run: RunInfo; metrics: RunMetrics | undefined; error?: Error | null; retry?: () => void };

/** Phase timings are read (from the query "Where the time goes" shares) only for a run that measured them. */
export function TrainingLoopFlow(props: Props) {
  return props.run.config.measure_phases === true ? <Timed {...props} /> : <Drawing {...props} rows={NO_ROWS} />;
}

function Timed(props: Props) {
  const query = usePhases(props.run.id);
  return <Drawing {...props} rows={query.data} error={props.error ?? (query.isError ? query.error : null)}
    retry={props.retry ?? (() => void query.refetch())} />;
}

function Drawing({ run, metrics, error, retry, rows }: Props & { rows: TrainingRecord["phases"] | undefined }) {
  const lesson = isTrainingLesson(run);
  const record = useMemo<TrainingRecord | undefined>(() => metrics && rows ? {
    run, steps: metrics.steps, evals: metrics.evals, saved: metrics.saved, phases: rows, lesson,
  } : undefined, [run, metrics, rows, lesson]);
  const flow = useMemo(() => record && trainingFlow(record), [record]);
  const [selected, setSelected] = useState<string | null>(null);
  return <ProcessFlow label="One training step, and what the loop did" record={flow} loading="Loading the run's records"
    error={error} retry={retry} selected={selected} onSelect={setSelected}
    detail={node => record ? <Detail id={node.id} record={record} /> : null} />;
}
