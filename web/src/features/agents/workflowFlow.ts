/**
 * A workflow as a process flow (lab-e5i phase 2): the steps `server/modellab/agents/workflows.py`
 * runs for each workflow, and one run's record flowing through them.
 *
 * Before a run (`workflowPlan`) the steps are the plan written here from the code's structure:
 * each id and label is the stage the server records for that step, and a test checks them
 * against the stages of runs the server's own code made (`workflowFixture.json`), so the plan
 * cannot drift from the code. After or during a run (`workflowFlow`) each box is a recorded
 * stage, with the stage's own label, state and times; a step the run has not recorded is the
 * plan's, "not reached" (the run ended first) or "not started" (a live or waiting run may still
 * reach it). The last box is the code's check of the answer, from `record.check`.
 *
 * States (the old drawing's ten, on the component's eight): a running stage is running, or
 * waiting when it is the person's approval of a waiting run; done, failed and stopped are the
 * stage's own; a stage replayed from the journal is done with "Replayed from the journal"; a
 * step with no stage is not reached or not started; a route the router did not choose is
 * skipped ("Not chosen"); the check is done or failed with "Passed the check" or "Failed the
 * check". A stage the lab altered on purpose keeps the tag "injected".
 *
 * The evaluator's rounds are unrolled, one draft and one review box per round (decision 9 of
 * the design: at most `MAX_ROUNDS`, 4, each with its own draft and verdict). Before a run they
 * are one draft and one review with a loop back, since how many rounds will run is not known.
 *
 * One figure a box: the stage's time on the run's clock (`ended_ms − started_ms`, two readings
 * of the lab's clock, measured), shown "not recorded" for a finished stage the record holds no
 * time for, and none for a step still running or waiting (the browser's clock is not the
 * server's). Tokens, the bytes and each call's context are in the step's detail.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord, NodeKind, StepState } from "../../components/processFlow/types";
import { shortId } from "../../components/recordNames";
import { isLive, type RunRecord, type Stage, type WorkflowId } from "./api";
import { endWord, LEFT_RUNNING } from "./shared";

interface PlanStep { id: string; label: string; kind: NodeKind }
interface PlanEdge { from: string; to: string; label?: string; back?: true }
interface Plan { steps: PlanStep[]; edges: PlanEdge[]; fanOut?: Record<string, "all" | "one"> }

/** The code's check of the final answer: `check_answer` in workflows.py, after every workflow. */
export const CHECK = { id: "check", label: "The code checks the answer", kind: "check" } as const;

const STAGE_KIND: Record<Stage["kind"], NodeKind> = { call: "model", code: "code", gate: "check", approval: "person", tool: "tool" };
const FACTS: PlanStep = { id: "facts", label: "The code reads the facts", kind: "code" };
const CHAIN: PlanStep[] = [FACTS,
  { id: "extract", label: "Call 1: list the numbers", kind: "model" },
  { id: "gate-1", label: "Gate 1: are the numbers in the facts?", kind: "check" },
  { id: "formula", label: "Call 2: write the arithmetic", kind: "model" },
  { id: "gate-2", label: "Gate 2: is it arithmetic on those numbers?", kind: "check" },
  { id: "write", label: "Call 3: write the answer", kind: "model" },
  { id: "gate-3", label: "Gate 3: does the answer keep the result?", kind: "check" }];

/** One after another, each into the next, then the check. */
function line(steps: PlanStep[], labels: Record<string, string> = {}): Plan {
  const all = [...steps, CHECK];
  return { steps: all, edges: all.slice(1).map((s, i) => ({ from: all[i]!.id, to: s.id, ...(labels[all[i]!.id] ? { label: labels[all[i]!.id] } : {}) })) };
}

export interface PlanOptions {
  /** The votes chosen (`VOTE_CHOICES`: 3 or 5). */
  votes?: number;
  /** The routes the server lists, key and title, in its order. */
  routes?: [string, string][];
  /** The evaluator's rounds at most. */
  rounds?: number;
}

/** The steps the code runs for one workflow, before a run: each is the stage the server records for it. */
export function planFor(pattern: WorkflowId, { votes = 3, routes = [], rounds }: PlanOptions = {}): Plan {
  switch (pattern) {
    case "single":
      return line([FACTS, { id: "answer", label: "One call answers", kind: "model" }]);
    case "chain":
      return line(CHAIN);
    case "durable":
      return line([...CHAIN, { id: "note", label: "The code writes the line to the notes", kind: "tool" }]);
    case "approval":
      return line([FACTS, { id: "line", label: "Call 1: write the line", kind: "model" }, { id: "gate", label: "Gate: one short line?", kind: "check" },
        { id: "approve", label: "Waiting for your approval", kind: "person" }, { id: "write", label: "The code writes the line", kind: "tool" }],
      { approve: "approved" });
    case "routing": {
      const branches = routes.map(([key, title]) => ({ id: `route-${key}`, label: `Call 2: ${title}`, kind: "model" as const }));
      return { steps: [{ id: "classify", label: "Call 1: choose a route", kind: "model" }, ...branches, CHECK],
        edges: [...branches.map(b => ({ from: "classify", to: b.id })), ...branches.map(b => ({ from: b.id, to: CHECK.id }))], fanOut: { classify: "one" } };
    }
    case "sections": {
      const parts = [1, 2, 3].map(i => ({ id: `section-${i}`, label: `Section ${i}`, kind: "model" as const }));
      const join: PlanStep = { id: "join", label: "The code joins the answers", kind: "code" };
      return { steps: [...parts, join, CHECK], edges: [...parts.map(p => ({ from: p.id, to: join.id })), { from: join.id, to: CHECK.id }] };
    }
    case "votes": {
      const many = Array.from({ length: votes }, (_, i) => ({ id: `vote-${i + 1}`, label: `Vote ${i + 1}`, kind: "model" as const }));
      const tally: PlanStep = { id: "tally", label: "The code counts the votes", kind: "code" };
      return { steps: [FACTS, ...many, tally, CHECK], fanOut: { facts: "all" },
        edges: [...many.map(v => ({ from: FACTS.id, to: v.id })), ...many.map(v => ({ from: v.id, to: tally.id })), { from: tally.id, to: CHECK.id }] };
    }
    case "evaluator":
      return { steps: [FACTS, { id: "draft-1", label: "Draft 1", kind: "model" }, { id: "review-1", label: "Review 1", kind: "model" }, CHECK],
        edges: [{ from: FACTS.id, to: "draft-1" }, { from: "draft-1", to: "review-1" }, { from: "review-1", to: CHECK.id, label: "approved" },
          { from: "review-1", to: "draft-1", back: true, label: `not approved: a new draft with the feedback${rounds ? `, up to ${rounds} rounds in all` : ""}` }] };
  }
}

/** The evaluator's recorded rounds, unrolled: a draft and a review box per round the record holds. */
function evaluatorRounds(record: RunRecord): Plan {
  const stages = record.workflow?.stages ?? [];
  const drafted = Math.max(1, ...stages.map(s => /^draft-(\d+)$/.exec(s.id)).map(m => m ? Number(m[1]) : 0));
  const steps: PlanStep[] = [FACTS];
  const edges: PlanEdge[] = [{ from: FACTS.id, to: "draft-1" }];
  const verdicts = record.workflow?.rounds ?? [];
  for (let r = 1; r <= drafted; r++) {
    steps.push({ id: `draft-${r}`, label: `Draft ${r}`, kind: "model" });
    const review = `review-${r}`;
    if (r < drafted || stages.some(s => s.id === review)) {
      steps.push({ id: review, label: `Review ${r}`, kind: "model" });
      edges.push({ from: `draft-${r}`, to: review });
      if (r < drafted) edges.push({ from: review, to: `draft-${r + 1}`, label: "not approved" });
    }
  }
  const last = steps.at(-1)!.id;
  const verdict = verdicts.at(-1);
  edges.push({ from: last, to: CHECK.id, ...(last.startsWith("review-") && verdict ? { label: verdict.approved ? "approved" : verdict.approved === false ? "not approved: rounds used up" : "reply not readable" } : {}) });
  steps.push(CHECK);
  return { steps, edges };
}

const routesFrom = (overviewRoutes: Record<string, { title: string }>): [string, string][] => Object.entries(overviewRoutes).map(([k, r]) => [k, r.title]);

/** The plan as a flow, before a run. */
export function workflowPlan(pattern: WorkflowId, options: PlanOptions = {}): FlowRecord {
  const plan = planFor(pattern, options);
  return {
    mode: "plan",
    source: "The steps in server/modellab/agents/workflows.py, in the order its code runs them.",
    nodes: plan.steps.map(s => ({ id: s.id, label: s.label, kind: s.kind, state: "not_started", ...(plan.fanOut?.[s.id] ? { fanOut: plan.fanOut[s.id] } : {}) })),
    edges: plan.edges.map(e => ({ from: e.from, to: e.to, taken: null, ...(e.label ? { label: e.label } : {}), ...(e.back ? { back: true } : {}) })),
  };
}

const time = (stage: Stage): Figure[] | undefined => {
  if (stage.state === "running") return undefined;
  const value = stage.started_ms != null && stage.ended_ms != null ? Math.round((stage.ended_ms - stage.started_ms) * 10) / 10 : null;
  return [{ label: "time", value, unit: "ms", basis: "measured" }];
};

const when = (iso: string) => new Date(iso).toLocaleString("en-GB", { timeZone: "UTC", hour12: false }) + " UTC";

/** One run of a workflow as a flow: the plan's steps, each set by the stage the record holds for it. */
export function workflowFlow(record: RunRecord, overviewRoutes: Record<string, { title: string }> = {}): FlowRecord {
  const pattern = record.pattern as WorkflowId;
  const plan = pattern === "evaluator" ? evaluatorRounds(record)
    : planFor(pattern, { votes: record.settings.votes, routes: routesFrom(overviewRoutes), rounds: record.settings.rounds });
  const stages = new Map((record.workflow?.stages ?? []).map(s => [s.id, s]));
  const live = isLive(record);
  // A step the run has not reached may still come while it runs or waits for a person.
  const yet: StepState = live || record.state === "waiting" ? "not_started" : "not_reached";
  const route = record.workflow?.route;
  const reached = (id: string) => id === CHECK.id ? !!record.check : stages.has(id);

  const nodes: FlowNode[] = plan.steps.map(step => {
    const stage = stages.get(step.id);
    const node: FlowNode = { id: step.id, label: stage?.label ?? step.label, kind: stage ? STAGE_KIND[stage.kind] : step.kind, state: yet };
    if (plan.fanOut?.[step.id]) node.fanOut = plan.fanOut[step.id];
    if (step.id === CHECK.id) {
      const check = record.check;
      if (check) Object.assign(node, check.passed == null ? { state: "skipped", stateNote: "Not checked" }
        : { state: check.passed ? "done" : "failed", stateNote: check.passed ? "Passed the check" : "Failed the check" });
      return node;
    }
    if (!stage) {
      // The router chose another route: the code reached the choice and did not run this one.
      if (step.id.startsWith("route-") && route?.chosen && stages.has(`route-${route.chosen}`)) Object.assign(node, { state: "skipped", stateNote: "Not chosen" });
      return node;
    }
    // A stage still running in a record no one is running now was going when the lab stopped: its outcome is not known.
    const cut = stage.state === "running" && !live && record.state === "running";
    node.state = cut ? "stopped" : stage.state === "running" ? (stage.kind === "approval" && record.state === "waiting" ? "waiting" : "running") : stage.state;
    node.stateNote = cut ? LEFT_RUNNING.step : stage.source === "replayed" && stage.state === "done" ? "Replayed from the journal"
      : stage.source === "refused" ? "Refused: its inputs changed"
        : stage.state === "running" && stage.kind === "approval" && record.state === "waiting" ? "Yours to approve or reject, below"
          // A stage's own words on why it ended as it did (a gate's verdict, the route chosen, the review's, the tally's);
          // a tool stage's are its idempotency key, which its detail shows.
          : stage.kind !== "tool" && stage.detail ? stage.detail : undefined;
    if (!node.stateNote) delete node.stateNote;
    const figures = time(stage);
    if (figures) node.figures = figures;
    if (stage.altered) node.tags = ["injected"];
    return node;
  });

  const edges: FlowEdge[] = plan.edges.map(e => {
    const decided = reached(e.to) || (!live && record.state !== "waiting");
    const edge: FlowEdge = { from: e.from, to: e.to, taken: decided ? reached(e.from) && reached(e.to) : null };
    let label = e.label;
    if (e.from === "classify" && route?.chosen && e.to === `route-${route.chosen}`) label = route.right ? "chosen: the route the task was written for" : "chosen: a misroute";
    if (label) edge.label = label;
    if (e.back) { edge.back = true; edge.taken = null; }
    return edge;
  });
  // A run that ended before its last step still had its answer checked: the arrow from where it ended.
  const recorded = record.workflow?.stages ?? [];
  const into = plan.edges.filter(e => e.to === CHECK.id && !e.back).map(e => e.from);
  const endedAt = recorded.at(-1)?.id;
  if (record.check && endedAt && !into.some(reached) && !edges.some(e => e.from === endedAt && e.to === CHECK.id)) {
    edges.push({ from: endedAt, to: CHECK.id, taken: true, label: record.ended ? endWord[record.ended].toLowerCase() : "ended" });
    // It left the step another way than the plan's, so the step chose none of its branches.
    const left = nodes.find(n => n.id === endedAt);
    if (left) delete left.fanOut;
  }

  const totals = record.totals;
  const total: Figure[] = totals ? [{ label: record.pattern === "approval" ? "time on the lab’s clock, not counting the wait for you" : "time on the lab’s clock", value: totals.wall_ms, unit: "ms", basis: "measured" },
    { label: "model calls", value: totals.model_calls, unit: "count", basis: "measured" }] : [];
  return {
    mode: live ? "live" : "recorded",
    source: `Workflow run ${shortId(record.id, "agentRun")}, started ${when(record.created_at)}, from its saved record${live ? ", read again while it runs" : ""}`,
    nodes, edges,
    ...(total.length ? { total } : {}),
  };
}
