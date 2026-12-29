/**
 * A GPT training run's loop as a process flow (lab-e5i phase 7), from the run's own records:
 * the run (`/api/runs/{id}`), its per-step and evaluation rows (`/metrics`) and, when phase
 * timing was on, its timed intervals (`/phases`).
 *
 * The steps are those of `train_gpt` in `server/modellab/training/loop.py`, in its order: the
 * starting weights saved when the run asks (before the loop), then each step: prepare the
 * batch, move it to the device, make predictions (and measure the loss), find gradients,
 * update the weights; then, on some steps, evaluate, save a checkpoint, or else save a
 * snapshot. The names are the run page's own (`phaseTimings.ts`), so a box and its row in
 * "Where the time goes" share one name.
 *
 * Folded (design decision 9): a run's steps are many and alike, so the five boxes are drawn
 * once, each with how many times it ran, and one arrow back with its count. Evaluation and the
 * saves hang off the update as side steps, each with how many times it ran (counted from the
 * records), labelled with the interval that decides it. The box ids never change, so a live
 * run's flow only changes its counts, states and figures, and is never refolded mid-run.
 *
 * Figures: the latest step's loss on "Making predictions" and the latest held-back loss on
 * "Evaluating progress" (both measured); with phase timing on, each box's share of the
 * measured time (worked out from the measured seconds, as "Where the time goes" does). The
 * weight measurement runs around the optimiser's step and has its own phase (lab-7va), so the
 * "Updating weights" box's share is the two together, with the measurement's own share beside
 * it when the run measured and its intervals recorded it; intervals from before that phase
 * existed lack its key and hold the measurement inside the optimiser's time. The
 * record does not say which part of a step a failure stopped in, so a failed run's loop boxes
 * keep what they ran and the end box says after which reported step it failed.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord, NodeKind, StepState } from "../../components/processFlow/types";
import type { RunInfo, RunPhaseRow, TrainingPhase } from "../../api/types";
import { figureValue } from "../../components/processFlow/words";
import { phases as PHASES } from "./phaseTimings";

export const LOOP = ["data", "transfer", "forward", "backward", "optimiser"] as const;
export const SIDE = ["evaluation", "checkpoint", "snapshot"] as const;

export interface TrainingRecord {
  run: Pick<RunInfo, "id" | "status" | "step" | "total_steps" | "error" | "checkpoints"> & { snapshots?: number[] | undefined;
    config: Record<string, unknown> };
  steps: { step: number; loss: number }[];
  evals: { step: number; val_loss: number }[];
  saved?: { checkpoints: number[]; snapshots: number[] } | undefined;
  /** The timed intervals; empty when phase timing was off. */
  phases: Pick<RunPhaseRow, "start_step" | "step" | "steps" | "seconds" | "elapsed_s">[];
  /** A guided training lesson measures at each checkpoint instead of every `eval_interval` steps. */
  lesson?: boolean;
}

const KINDS: Record<TrainingPhase, NodeKind> = {
  data: "data", transfer: "data", forward: "model", backward: "model", optimiser: "code", weight_measurement: "code",
  evaluation: "check", checkpoint: "data", snapshot: "data", other: "code",
};
const LABEL = Object.fromEntries(PHASES.map(p => [p.key, p.label])) as Record<TrainingPhase, string>;
const count = (n: number) => n.toLocaleString("en-GB");
const steps = (n: number) => `${count(n)} ${n === 1 ? "step" : "steps"}`;
const loss = (label: string, value: number): Figure => ({ label, value, text: value.toFixed(3), unit: "score", basis: "measured" });
const num = (value: unknown) => typeof value === "number" ? value : 0;

export function trainingFlow(record: TrainingRecord): FlowRecord {
  const { run } = record;
  const config = run.config;
  const status = run.status;
  const planned = num(config.steps) || run.total_steps;
  const latest = record.steps.at(-1);
  const done = latest?.step ?? run.step;
  const live = status === "running" || status === "paused";
  const plan = status === "queued" || (done === 0 && live && !record.steps.length && !run.checkpoints.length);
  const checkpoints = record.saved?.checkpoints ?? run.checkpoints;
  const snapshots = record.saved?.snapshots ?? run.snapshots ?? [];
  const initial = checkpoints.includes(0) || (plan && config.save_initial === true);

  // Shares of the measured active time, as "Where the time goes" adds them up.
  const timed = record.phases.length > 0;
  const seconds = Object.fromEntries(PHASES.map(p => [p.key, record.phases.reduce((a, row) => a + (row.seconds[p.key] ?? 0), 0)])) as Record<TrainingPhase, number>;
  const measuredIntervals = record.phases.filter(row => row.seconds.weight_measurement !== undefined);
  const elapsed = record.phases.reduce((a, row) => a + row.elapsed_s, 0);
  const timedSteps = record.phases.reduce((a, row) => a + row.steps, 0);
  const share = (key: TrainingPhase): Figure[] => {
    if (!timed || elapsed <= 0) return [];
    // The starting save is timed as a checkpoint (`_save_training_checkpoint`), so its time is in that share.
    const whole: Figure = { label: key === "checkpoint" && checkpoints.includes(0) ? "share of measured time, with the starting save" : "share of measured time",
      value: (key === "optimiser" ? seconds.optimiser + seconds.weight_measurement : seconds[key]) / elapsed, unit: "share", basis: "worked_out" };
    if (key !== "optimiser" || config.measure_weight_updates !== true || !measuredIntervals.length) return [whole];
    const some = measuredIntervals.length < record.phases.length;
    return [whole, { label: `of it, measuring weight movement${some
      ? `, in steps ${count(Math.min(...measuredIntervals.map(r => r.start_step)))}–${count(Math.max(...measuredIntervals.map(r => r.step)))}` : ""}`,
    value: seconds.weight_measurement / elapsed, unit: "share", basis: "worked_out" }];
  };

  const loopState: StepState = status === "running" ? "running" : status === "paused" ? "waiting" : done > 0 ? "done" : "not_reached";
  const nodes: FlowNode[] = [];
  const edges: FlowEdge[] = [];
  if (initial) nodes.push({ id: "initial", label: "Save the starting weights", kind: "data", state: checkpoints.includes(0) ? "done" : "not_started",
    stateNote: "Before the first step" });
  for (const key of LOOP) {
    const figures = [...(key === "forward" && latest ? [loss(`loss at step ${count(latest.step)}`, latest.loss)] : []), ...share(key)];
    nodes.push({ id: key, label: LABEL[key], kind: KINDS[key], state: done > 0 ? loopState : live ? "not_started" : "not_reached",
      ...(done > 0 ? { rounds: done } : {}), ...(figures.length ? { figures } : {}) });
  }
  if (initial) edges.push({ from: "initial", to: "data", taken: done > 0 });
  for (let i = 1; i < LOOP.length; i++) edges.push({ from: LOOP[i - 1]!, to: LOOP[i]!, taken: done > 0 });
  edges.push({ from: "optimiser", to: "data", back: true, label: "the next step", taken: done > 1 ? true : live ? null : false, ...(done > 1 ? { times: done - 1 } : {}) });

  // Side steps: how many times each ran, from the records.
  const side = (key: (typeof SIDE)[number], at: number[], rule: string, off = false, figures: Figure[] = []) => {
    const ran = at.length;
    const state: StepState = off ? "skipped" : ran > 0 ? "done" : live ? "not_started" : "not_reached";
    // What comes after a side step is said in words: an arrow back from each would draw a bracket
    // each beside the update's (tried: four brackets squeezed the boxes to half their width).
    const after = key === "evaluation" ? "Then a save, if one is due on that step, then the next step" : key === "snapshot" ? "Then the next step" : undefined;
    nodes.push({ id: key, label: LABEL[key], kind: KINDS[key], state, ...(off ? { stateNote: "Off for this run" } : {}),
      ...(after ? { after } : {}),
      // A step that is off for this run has no share of the time, not a share of 0.
      ...(ran > 0 ? { rounds: ran } : {}), ...([...figures, ...(off ? [] : share(key))].length ? { figures: [...figures, ...(off ? [] : share(key))] } : {}) });
    // In a live run a side step not yet run may still run: undecided, not "not taken".
    edges.push({ from: "optimiser", to: key, label: rule, taken: ran > 0 ? true : live ? null : false });
  };
  const lastEval = record.evals.at(-1);
  side("evaluation", record.evals.map(row => row.step).filter(step => step > 0),
    record.lesson ? "with each checkpoint" : `every ${steps(num(config.eval_interval))} and at the last`, false,
    lastEval ? [loss(`held-back loss at step ${count(lastEval.step)}`, lastEval.val_loss)] : []);
  side("checkpoint", checkpoints.filter(step => step > 0), `every ${steps(num(config.checkpoint_interval))}, at the last and on Stop`);
  const snapshotEvery = num(config.snapshot_interval);
  side("snapshot", snapshots, snapshotEvery > 0 ? `every ${steps(snapshotEvery)} without a checkpoint` : "never: the snapshot interval is 0", snapshotEvery <= 0);

  // The end: how the run left the loop.
  const ended = status === "finished" || status === "stopped" || status === "failed" || status === "interrupted";
  const endLabel = { finished: "Finished", stopped: "Stopped", failed: "Failed", interrupted: "Interrupted" }[status as "finished"] ?? "The last step";
  const endNote = status === "finished" ? `After step ${count(done)}, the last`
    : status === "stopped" ? `You stopped it after step ${count(done)}`
    // Interrupted: the lab stopped while it trained (the worker marks it so at the next start); it did not fail.
    : status === "interrupted" ? `The lab stopped after step ${count(done)} was recorded${run.error?.message ? `: ${run.error.message}` : ""}`
    : status === "failed" ? `After step ${count(done)} was recorded${run.error?.message ? `: ${run.error.message}` : ""}`
    : plan ? `Step ${count(planned)}` : `Step ${count(planned)}; ${steps(done)} done so far`;
  nodes.push({ id: "end", label: endLabel, kind: "end",
    state: status === "finished" ? "done" : status === "stopped" || status === "interrupted" ? "stopped" : status === "failed" ? "failed" : "not_started",
    stateNote: endNote });
  // A finished or stopped run's last act is a checkpoint (`is_last`, or the save on Stop); a failure can come anywhere in a step.
  if (ended && status !== "finished" && status !== "stopped") edges.push({ from: "optimiser", to: "end", taken: true, label: status });
  else edges.push({ from: "checkpoint", to: "end", taken: ended ? true : live ? null : false, label: status === "stopped" ? "on Stop" : "after the last step" });

  const total: Figure[] = plan ? [{ label: "steps", value: planned, unit: "count", basis: "planned" }]
    : [{ label: `steps done, of ${count(planned)} planned`, value: done, unit: "count", basis: "measured" }];
  if (timed && timedSteps > 0) total.push({ label: "measured time a step, evaluation and saves included", value: elapsed * 1000 / timedSteps, unit: "ms", basis: "worked_out" });
  const measures = config.measure_phases === true;
  const note = timed
    ? `Phase times cover ${steps(timedSteps)}; other step work (reporting, clearing gradients, the timing itself) took ${figureValue({ label: "", value: elapsed > 0 ? seconds.other / elapsed : 0, unit: "share", basis: "worked_out" })} of the measured time`
    : !measures ? `Phase timing ${plan ? "is" : "was"} off for this run, so the boxes carry no share of the time`
    : ended ? "Phase timing was on, but no timed interval was written before the run ended"
    : "Phase timing is on; the shares appear once the first interval, of up to ten steps, is written";
  return {
    mode: plan ? "plan" : live ? "live" : "recorded",
    source: plan ? `Run ${run.id}: the steps train_gpt in server/modellab/training/loop.py will run.`
      : `Run ${run.id}: its step, evaluation and save records${timed ? " and phase timings" : ""}; the steps as train_gpt in server/modellab/training/loop.py runs them`,
    nodes, edges, total, note,
  };
}
