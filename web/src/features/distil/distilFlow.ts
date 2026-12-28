/**
 * The distillation lesson's flows for the shared `ProcessFlow` (lab-e5i), each a pure function
 * of a server record:
 *
 * - `funnelFlow`: a set's cleaning funnel (`funnel.json`'s `stages`, in the order the code runs
 *   them: protect before the teacher labels again), one box a step with the lines in and out,
 *   each arrow the lines removed. Before a set exists, `planFlow` draws the server's own list of
 *   steps (`POST /api/distil/plan`'s `steps`) with the plan's figures marked "planned" and no
 *   removal counts.
 * - `pipelineFlow`: the whole pipeline (teacher writes, cleaning, teacher labels, student
 *   trained, scored once), from the recorded set and the one read (`distilRecorded.json`).
 * - `loopFlow`: one arm's training loop, from a student's own record (`arms`), or the plan of
 *   one from a candidate's settings before any student is trained.
 *
 * Every figure here is a field of the record; nothing is invented. A step that did not run has
 * no figure.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord, NodeKind, StepState } from "../../components/processFlow/types";
import type { ArmRecord, Candidate, Plan, SetRecord, Stage } from "./distilApi";

const count = (label: string, value: number | null, basis: Figure["basis"] = "measured"): Figure => ({ label, value, unit: "count", basis });

const KINDS: Record<string, NodeKind> = {
  plan: "data", generate: "model", parse: "code", exact: "code", near: "code", protect: "check", relabel: "model",
  balance: "code", split: "data",
};

const STATES: Record<string, StepState> = {
  done: "done", running: "running", not_started: "not_started", not_reached: "not_reached", skipped: "skipped",
  failed: "failed", waiting: "waiting", stopped: "stopped",
};

/** What each removal is called on its arrow: the reasons the step's record gives, with their counts. */
function removedWords(stage: Stage): string | undefined {
  if (stage.removed.length === 0) return undefined;
  return stage.removed.map(entry => `${entry.reason} ${entry.count.toLocaleString("en-GB")}`).join("; ");
}

/** The figures on a step's box: what came in, what left, and the one the step is about. */
function stageFigures(stage: Stage): Figure[] {
  if (stage.id === "plan") {
    return [count("calls planned", Number(stage.figures.calls ?? stage.left)), count("lines asked for", Number(stage.figures.lines_asked ?? 0))];
  }
  if (stage.id === "generate") {
    return [count("calls ended ok", Number(stage.figures.ok ?? 0)), count("calls that failed", Number(stage.figures.failed ?? 0)),
      count("lines written", stage.left)];
  }
  if (stage.id === "split") {
    return [count("training lines", Number(stage.figures.train ?? 0)), count("held back (the teacher-written test)", Number(stage.figures.held ?? 0))];
  }
  return [count("lines in", stage.entered), count("lines out", stage.left), count("removed", stage.entered - stage.left)];
}

/** A set's funnel as a flow: live while the set is written, recorded once it has ended. */
export function funnelFlow(set: Pick<SetRecord, "id" | "state" | "funnel">): FlowRecord | undefined {
  const funnel = set.funnel;
  if (!funnel) return undefined;
  const live = set.state === "running" || set.state === "stopping";
  const nodes: FlowNode[] = funnel.stages.map(stage => {
    const node: FlowNode = {
      id: stage.id, label: stage.label, kind: KINDS[stage.id] ?? "code", state: STATES[stage.state] ?? "not_started",
      figures: stageFigures(stage),
    };
    if (stage.id === "protect") {
      node.highlight = "the evidence the test was not leaked";
      node.marks = ["letters and words, not meanings"];
      node.stateNote = `Removed ${funnel.leakage.removed} close to a held-back query: test ${funnel.leakage.test}, development ${funnel.leakage.dev}, outside the task ${funnel.leakage.outside}`;
    }
    if (stage.id === "relabel") node.marks = [funnel.cleaning.relabel_filter ? "filter on" : "filter off"];
    if (stage.id === "near") node.stateNote = `Threshold ${funnel.cleaning.near_threshold} of shared three-letter pieces`;
    return node;
  });
  const edges: FlowEdge[] = funnel.stages.slice(1).map((stage, index) => {
    const before = funnel.stages[index]!;
    const edge: FlowEdge = { from: before.id, to: stage.id, taken: stage.state === "done" ? true : null };
    const words = removedWords(before);
    if (words) edge.label = `removed: ${words}`;
    return edge;
  });
  return {
    mode: live ? "live" : "recorded",
    source: `Set ${set.id}: its funnel.json, written by the funnel's code from the set's journals (server/modellab/distil/topics.py clean)`,
    nodes, edges,
    total: [count("training lines", funnel.counts.train), count("held back", funnel.counts.held)],
    note: funnel.order_note,
  };
}

/** Before a set: the server's own list of the funnel's steps, with the plan's figures marked planned. */
export function planFlow(plan: Plan): FlowRecord | undefined {
  if (!plan.steps.length) return undefined;
  const nodes: FlowNode[] = plan.steps.map(step => {
    const node: FlowNode = { id: step.id, label: step.label, kind: KINDS[step.id] ?? "code", state: "not_started" };
    if (step.id === "plan") node.figures = [count("calls planned", plan.calls, "planned"), count("lines asked for", plan.lines_asked, "planned")];
    if (step.id === "protect") node.highlight = "the evidence the test was not leaked";
    return node;
  });
  const edges: FlowEdge[] = plan.steps.slice(1).map((step, index) => ({ from: plan.steps[index]!.id, to: step.id, taken: null }));
  return { mode: "plan", source: "The plan worked out by the lab's code (POST /api/distil/plan); nothing has been sent.", nodes, edges };
}

/** The recorded pipeline's figures, as `distilRecorded.json` keeps them. */
export interface RecordedPipeline {
  set: { id: string; stages: { id: string; entered: number; left: number; removed: Record<string, number> }[]; counts: { train: number; held: number } };
  teacher: { model: string };
  test_n: number;
  models: { id: string; test: { k: number; n: number } }[];
  median_hard_seed: number;
}

/** Teacher → lines → cleaning → labels → student → test, from the recorded set and the one read. */
export function pipelineFlow(recorded: RecordedPipeline): FlowRecord {
  const stage = (id: string) => recorded.set.stages.find(entry => entry.id === id);
  const generate = stage("generate"), protect = stage("protect"), relabel = stage("relabel"), balance = stage("balance"), split = stage("split");
  const model = (id: string) => recorded.models.find(entry => entry.id === id)?.test.k ?? null;
  const student = `gpt-hard-seed-${recorded.median_hard_seed}`;
  const nodes: FlowNode[] = [
    { id: "teacher", label: `The teacher (${recorded.teacher.model}) writes queries`, kind: "model", state: "done",
      figures: [count("calls", generate?.entered ?? null), count("lines written", generate?.left ?? null)] },
    { id: "clean", label: "Code cleans them", kind: "code", state: "done", stateNote: "Parse and check, exact and near duplicates, protect the held-back queries",
      figures: [count("lines in", generate?.left ?? null), count("lines out", protect?.left ?? null)] },
    { id: "labels", label: "The teacher labels each line again", kind: "model", state: "done",
      figures: [count("lines labelled", relabel?.entered ?? null), count("labels kept", relabel?.left ?? null)] },
    { id: "balance", label: "Balance: each label capped", kind: "code", state: "done",
      figures: [count("lines in", balance?.entered ?? null), count("lines out", balance?.left ?? null)] },
    { id: "split", label: "Split", kind: "data", state: "done",
      figures: [count("training lines", recorded.set.counts.train), count("held back", recorded.set.counts.held)] },
    { id: "student", label: "A small student is trained on the labels", kind: "code", state: "done", stateNote: "The lab's GPT, from nothing; and a word counter on the same lines",
      figures: [count("training lines", split ? recorded.set.counts.train : null)] },
    { id: "test", label: "Scored once on queries the teacher never wrote", kind: "check", state: "done",
      highlight: "the one read of the test split",
      figures: [count(`teacher right, of ${recorded.test_n}`, model("teacher")), count(`GPT student right (median seed), of ${recorded.test_n}`, model(student)),
        count(`keyword rule right, of ${recorded.test_n}`, model("rule"))] },
  ];
  const ids = nodes.map(node => node.id);
  const edges: FlowEdge[] = ids.slice(1).map((id, index) => ({ from: ids[index]!, to: id, taken: true }));
  return { mode: "recorded", source: `The recorded set ${recorded.set.id} and the one read of the test split (distilRecorded.json, 28 December 2026)`, nodes, edges };
}

/** One arm's training loop: a student's own arm record, or a candidate's plan before any is trained. */
export function loopFlow(arm: ArmRecord | null, candidate: Candidate, batch: number): FlowRecord {
  const steps = arm ? arm.steps_done : Number(candidate.settings.steps ?? candidate.steps);
  const checks = arm ? arm.curve.length : null;
  const last = arm?.curve.at(-1) ?? null;
  const state: StepState = arm ? "done" : "not_started";
  const basis: Figure["basis"] = arm ? "measured" : "planned";
  const nodes: FlowNode[] = [
    { id: "batch", label: "Draw a batch of training lines", kind: "data", state, rounds: arm ? steps : undefined,
      figures: [count("lines a batch", batch, "planned")] },
    { id: "forward", label: "Score the next character after “>”", kind: "code", state, rounds: arm ? steps : undefined },
    { id: "loss", label: arm?.arm === "soft" ? "Loss against the teacher’s probabilities" : "Loss against the teacher’s label", kind: "code", state,
      rounds: arm ? steps : undefined,
      figures: last?.loss != null ? [{ label: "loss at the last check", value: last.loss, text: last.loss.toFixed(3), unit: "score", basis: "measured" }] : undefined },
    { id: "update", label: "Update the weights", kind: "code", state, rounds: arm ? steps : undefined,
      figures: [count("updates", steps, basis)] },
    { id: "check", label: "Check on development and held-back lines", kind: "check", state,
      after: "Then the next batch",
      figures: arm && last ? [count(`development right, of ${last.dev_n}`, last.dev_right), count(`held back right, of ${last.held_n}`, last.held_right),
        count("checks", checks)] : undefined },
  ];
  const edges: FlowEdge[] = [
    { from: "batch", to: "forward", taken: arm ? true : null },
    { from: "forward", to: "loss", taken: arm ? true : null },
    { from: "loss", to: "update", taken: arm ? true : null },
    { from: "update", to: "batch", taken: arm ? true : null, back: true, times: arm ? Math.max(0, steps - 1) : undefined, label: "the next update" },
    { from: "update", to: "check", taken: arm ? true : null, label: "at each check" },
  ];
  return {
    mode: arm ? "recorded" : "plan",
    source: arm ? `This student's ${arm.arm} arm, seed ${arm.seed}: its record (server/modellab/distil/train.py train)`
      : `The steps server/modellab/distil/train.py train runs, with the ${candidate.name} setting; nothing trained yet`,
    nodes, edges,
    total: arm ? [{ label: "time training this arm", value: arm.seconds, unit: "s", basis: "measured" }] : undefined,
  };
}

/**
 * A set being written before its funnel exists (the teacher still writing): the funnel's own
 * steps, from the plan's list, with the calls the set's progress counts. Only the steps the job
 * has reached carry a figure; the cleaning steps run once the writing ends.
 */
export function writingFlow(set: Pick<SetRecord, "id" | "state" | "progress">, steps: Plan["steps"]): FlowRecord | undefined {
  const progress = set.progress;
  if (!steps.length || !progress) return undefined;
  const generating: StepState = set.state === "running" || set.state === "stopping" ? "running"
    : set.state === "failed" ? "failed" : set.state === "complete" ? "done" : "stopped";
  const nodes: FlowNode[] = steps.map(step => {
    const node: FlowNode = { id: step.id, label: step.label, kind: KINDS[step.id] ?? "code", state: "not_reached" };
    if (step.id === "plan") {
      node.state = "done";
      node.figures = [count("calls planned", progress.planned)];
    }
    if (step.id === "generate") {
      node.state = generating;
      node.figures = [count("calls written", progress.generated), count("calls not ok", progress.generation_not_ok)];
      if (set.state === "stopping") node.stateNote = "Stopping after the call in flight";
    }
    if (step.id === "protect") node.highlight = "the evidence the test was not leaked";
    return node;
  });
  const edges: FlowEdge[] = steps.slice(1).map((step, index) => ({ from: steps[index]!.id, to: step.id, taken: index === 0 ? true : null }));
  return { mode: "live", source: `Set ${set.id}: its progress as the teacher writes (GET /api/distil/sets/${set.id}); the cleaning steps run when the writing ends.`, nodes, edges };
}
