/**
 * One dataset build as a process flow (lab-e5i phase 5): a box for each stage the build's
 * report records (`build_report.stages`, each with its start and end on the build's clock),
 * in the order `builds.py` runs them, then the stages the code has still to run.
 *
 * The report is written into the dataset's record at the start of every stage
 * (`builds._record_stage`), with the stage before it closed, so even during a build every
 * finished stage has its measured time; the stage under way has none until it ends. Stages
 * not yet recorded come from the code's order (`BUILD_STAGES`): "Not started" while it builds,
 * "Not reached" once it has failed or been cancelled. Nothing is inferred.
 *
 * One figure a box: the stage's time, `end_ms − start_ms`, two readings of the build's one
 * monotonic clock (measured). Box ids are the stage names, which never change, so a new read
 * moves no box.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { DatasetBuildReport, DatasetInfo } from "../../api/types";
import { BUILD_STAGES, type BuildStage, stageName } from "./buildStages";

/** A time as the report holds it: in ms below a second (so 3 ms is not "0 s"), else in seconds. */
const time = (label: string, ms: number): Figure => ms < 1000 ? { label, value: Math.round(ms * 10) / 10, unit: "ms", basis: "measured" }
  : { label, value: Math.round(ms) / 1000, unit: "s", basis: "measured" };

export function buildFlow(dataset: DatasetInfo): FlowRecord | null {
  const report: DatasetBuildReport | null | undefined = dataset.build_report;
  if (!report) return null;
  const live = report.outcome === "building";
  const recorded = report.stages;
  const order = BUILD_STAGES.filter(s => s !== "spark" || report.processor === "spark");
  // The recorded stages in their order, then the code's stages still to come.
  const stages: { stage: BuildStage; start_ms?: number; end_ms?: number | null }[] = [...recorded];
  const after = recorded.length ? order.indexOf(recorded.at(-1)!.stage) + 1 : 0;
  for (const stage of order.slice(after)) if (!stages.some(s => s.stage === stage)) stages.push({ stage });

  const nodes: FlowNode[] = stages.map((s, i): FlowNode => {
    const base = { id: s.stage, label: stageName(s.stage, report.processor), kind: "code" as const };
    const last = i === recorded.length - 1;
    if (s.start_ms === undefined) return { ...base, state: live ? "not_started" : "not_reached" };
    const figures: Figure[] | undefined = s.end_ms != null ? [time("time", s.end_ms - s.start_ms)] : undefined;
    if (last && report.outcome === "failed") {
      return { ...base, state: "failed", ...(dataset.error?.message ? { stateNote: dataset.error.message } : {}), ...(figures ? { figures } : {}) };
    }
    if (s.end_ms == null) {
      // Its time is recorded when it ends: the record's note says so once, under the drawing.
      if (live) return { ...base, state: "running" };
      if (report.outcome === "cancelled") return { ...base, state: "stopped", stateNote: "Cancel was pressed while it ran" };
      if (report.outcome === "interrupted") return { ...base, state: "stopped", stateNote: "The lab stopped while it ran; no end was recorded" };
      return { ...base, state: "failed", stateNote: "No end was recorded" };
    }
    return { ...base, state: "done", ...(figures ? { figures } : {}) };
  });
  const edges: FlowEdge[] = nodes.slice(1).map((n, i) => ({ from: nodes[i]!.id, to: n.id,
    taken: n.state === "not_started" ? null : n.state !== "not_reached" }));

  const total: Figure[] = [];
  if (report.wall_ms != null) total.push(time("elapsed time", report.wall_ms));
  if (report.output) total.push({ label: "saved record files", value: report.output.record_bytes, unit: "bytes", basis: "measured" });
  const source = `Build attempt ${report.attempt_id.slice(0, 8)} of “${dataset.name}”, from its saved report${live
    ? ", read again each time the build’s progress moves to another stage" : ""}`;
  return { mode: live ? "live" : "recorded", source, nodes, edges, ...(total.length ? { total } : {}),
    ...(live ? { note: "A stage’s time is recorded when the next one starts or the build ends; the stages to come are the ones the code runs next" } : {}) };
}
