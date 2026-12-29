/**
 * The Workflows tab's flow against workflowFixture.json, whose runs the lab's own server code
 * made against the tests' scripted fake Ollama (server/tests/test_agents_workflow_fixture.py,
 * with its drift test), and against workflowEvidence.json, runs recorded from the real local
 * Ollama on the owner's Mac. The plan is written in the web; its steps are checked here against
 * the stages the server records, so it cannot drift from workflows.py.
 */
import { describe, expect, it } from "vitest";
import { layoutFlow } from "../../components/processFlow/layout";
import { prepare } from "../../components/processFlow/prepare";
import type { FlowRecord } from "../../components/processFlow/types";
import type { RunRecord, WorkflowId } from "./api";
import evidence from "./workflowEvidence.json";
import fixture from "./workflowFixture.json";
import durableEvidence from "./durableEvidence.json";
import { CHECK, planFor, workflowFlow, workflowPlan } from "./workflowFlow";

const runs = fixture.runs as unknown as Record<string, RunRecord>;
const live = fixture.live as unknown as RunRecord[];
const routes = fixture.overview.routes;
const routeList = Object.entries(routes).map(([k, r]) => [k, r.title] as [string, string]);
const state = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)?.state;
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const taken = (flow: FlowRecord) => flow.edges.filter(e => e.taken).map(e => `${e.from}>${e.to}`);
const drawable = (flow: FlowRecord) => prepare([{ title: "", record: flow }]).ok;

/** A run of each workflow in which every step is reached, so the plan's steps can be checked against them. */
const FULL: Record<WorkflowId, string> = { single: "single", chain: "chain", routing: "routing", sections: "sections", votes: "votes",
  evaluator: "evaluator", approval: "approval_approved", durable: "durable" };

describe("the plan", () => {
  it("names each step by the id and label the server records for it, for every workflow the server lists", () => {
    expect(Object.keys(FULL).sort()).toEqual(Object.keys(fixture.overview.workflows).sort());
    for (const [pattern, name] of Object.entries(FULL) as [WorkflowId, string][]) {
      const run = runs[name]!;
      const plan = planFor(pattern, { votes: run.settings.votes, routes: routeList });
      const planned = new Map(plan.steps.map(s => [s.id, s]));
      for (const stage of run.workflow!.stages) {
        // The evaluator's plan draws round 1 with a loop back; a later round's stage is named as round 1's with its number.
        const round = /^(draft|review)-(\d+)$/.exec(stage.id);
        const label = round && round[2] !== "1" ? planned.get(`${round[1]}-1`)?.label.replace("1", round[2]!) : planned.get(stage.id)?.label;
        expect(label, `${pattern}: ${stage.id}`).toBe(stage.label);
      }
      // Every planned step is a stage of some run of it, except the code's check (record.check) and routes not chosen.
      const recorded = new Set(Object.values(runs).filter(r => r.pattern === pattern).flatMap(r => r.workflow!.stages.map(s => s.id)));
      const missing = plan.steps.map(s => s.id).filter(id => !recorded.has(id) && id !== CHECK.id && !id.startsWith("route-"));
      expect(missing, pattern).toEqual([]);
      expect(drawable(workflowPlan(pattern, { votes: run.settings.votes, routes: routeList })), pattern).toBe(true);
    }
    // Routing's branches are the server's routes, in its order.
    expect(planFor("routing", { routes: routeList }).steps.filter(s => s.id.startsWith("route-")).map(s => s.id))
      .toEqual(Object.keys(routes).map(k => `route-${k}`));
  });

  it("draws every step not started, says one route is chosen and all votes run, and the evaluator's loop as a loop", () => {
    const votes = workflowPlan("votes", { votes: 5 });
    expect(votes.mode).toBe("plan");
    expect(votes.nodes.filter(n => n.id.startsWith("vote-"))).toHaveLength(5);
    expect(node(votes, "facts").fanOut).toBe("all");
    expect(node(workflowPlan("routing", { routes: routeList }), "classify").fanOut).toBe("one");
    const evaluator = workflowPlan("evaluator", { rounds: 3 });
    const back = evaluator.edges.filter(e => e.back);
    expect(back).toEqual([expect.objectContaining({ from: "review-1", to: "draft-1", label: expect.stringContaining("up to 3 rounds") })]);
    expect(evaluator.edges.every(e => e.taken === null)).toBe(true);
  });
});

describe("a recorded run", () => {
  it("draws every fixture run, with each recorded stage's own label and a time on each finished one", () => {
    for (const [name, run] of Object.entries(runs)) {
      const flow = workflowFlow(run, routes);
      expect(drawable(flow), name).toBe(true);
      expect(flow.mode, name).toBe("recorded");
      for (const stage of run.workflow!.stages) {
        const box = node(flow, stage.id);
        expect(box.label, name).toBe(stage.label);
        if (stage.state !== "running") expect(box.figures, `${name} ${stage.id}`).toEqual([{ label: "time", unit: "ms", basis: "measured",
          value: stage.started_ms != null && stage.ended_ms != null ? Math.round((stage.ended_ms - stage.started_ms) * 10) / 10 : null }]);
      }
    }
  });

  it("a chain that passes every gate takes one path from the facts to the check", () => {
    const flow = workflowFlow(runs.chain!, routes);
    expect(taken(flow)).toEqual(["facts>extract", "extract>gate-1", "gate-1>formula", "formula>gate-2", "gate-2>write", "write>gate-3", "gate-3>check"]);
    expect(node(flow, "check")).toMatchObject({ state: "done", stateNote: "Passed the check" });
    expect(node(flow, "gate-2").stateNote).toBe(runs.chain!.workflow!.stages.find(s => s.id === "gate-2")!.detail);
  });

  it("a chain broken on purpose stops at gate 1: the rest not reached, the injected output tagged, and the check reached from the gate", () => {
    const run = runs.chain_fault!;
    const flow = workflowFlow(run, routes);
    expect(node(flow, "extract").tags).toEqual(["injected"]);
    expect(node(flow, "gate-1")).toMatchObject({ state: "failed", stateNote: run.workflow!.stages.find(s => s.id === "gate-1")!.detail });
    for (const id of ["formula", "gate-2", "write", "gate-3"]) expect(state(flow, id)).toBe("not_reached");
    expect(node(flow, "check")).toMatchObject({ state: "failed", stateNote: "Failed the check" });
    expect(flow.edges.find(e => e.from === "gate-1" && e.to === "check")).toMatchObject({ taken: true, label: "stopped by a gate" });
    expect(flow.edges.find(e => e.from === "gate-1" && e.to === "formula")!.taken).toBe(false);
  });

  it("routing: the chosen route's edge taken, the others skipped, a misroute said on the edge", () => {
    const right = workflowFlow(runs.routing!, routes);
    expect(state(right, "route-garden_counts")).toBe("done");
    expect(right.nodes.filter(n => n.state === "skipped").map(n => n.id)).toEqual(["route-seed_order", "route-rota"]);
    expect(node(right, "route-rota").stateNote).toBe("Not chosen");
    expect(right.edges.find(e => e.to === "route-garden_counts")).toMatchObject({ taken: true, label: "chosen: the route the task was written for" });
    const wrong = workflowFlow(runs.routing_misroute!, routes);
    expect(wrong.edges.find(e => e.to === "route-rota")).toMatchObject({ taken: true, label: "chosen: a misroute" });
  });

  it("votes at five fan out from the facts and all join at the tally; no majority fails the tally", () => {
    const flow = workflowFlow(runs.votes!, routes);
    expect(flow.nodes.filter(n => n.id.startsWith("vote-")).every(n => n.state === "done")).toBe(true);
    expect(layoutFlow(flow.nodes, flow.edges).layers[1]).toEqual(["vote-1", "vote-2", "vote-3", "vote-4", "vote-5"]);
    expect(state(workflowFlow(runs.votes_no_majority!, routes), "tally")).toBe("failed");
  });

  it("the evaluator's rounds unrolled, one draft and one review a round, the lab's draft tagged injected", () => {
    const flow = workflowFlow(runs.evaluator!, routes);
    expect(flow.nodes.map(n => n.id)).toEqual(["facts", "draft-1", "review-1", "draft-2", "review-2", "check"]);
    expect(flow.edges.some(e => e.back)).toBe(false);
    expect(node(flow, "draft-1").tags).toEqual(["injected"]);
    expect(flow.edges.find(e => e.from === "review-1")).toMatchObject({ to: "draft-2", label: "not approved", taken: true });
    expect(flow.edges.find(e => e.from === "review-2")).toMatchObject({ to: "check", label: "approved", taken: true });
    const used = workflowFlow(runs.evaluator_rounds!, routes);
    expect(used.edges.find(e => e.from === "review-2")).toMatchObject({ to: "check", label: "not approved: rounds used up" });
    // The real evaluator run on the owner's Mac: three rounds.
    const real = workflowFlow(evidence.evaluator as unknown as RunRecord, routes);
    expect(real.nodes.filter(n => n.id.startsWith("review-"))).toHaveLength(3);
  });

  it("an approval waits for the person, and its later steps may still come", () => {
    const flow = workflowFlow(runs.approval_waiting!, routes);
    expect(node(flow, "approve")).toMatchObject({ kind: "person", state: "waiting", stateNote: "Yours to approve or reject, below" });
    expect(node(flow, "approve").figures).toBeUndefined();
    expect(state(flow, "write")).toBe("not_started");
    expect(state(flow, "check")).toBe("not_started");
    expect(flow.edges.find(e => e.from === "approve")!.taken).toBeNull();
    const approved = workflowFlow(runs.approval_approved!, routes);
    expect(node(approved, "approve")).toMatchObject({ state: "done", stateNote: "You approved it." });
    // The write's stage holds no times: "not recorded", never 0.
    expect(node(approved, "write").figures).toEqual([{ label: "time", value: null, unit: "ms", basis: "measured" }]);
    const rejected = workflowFlow(runs.approval_rejected!, routes);
    expect(state(rejected, "write")).toBe("not_reached");
    expect(rejected.edges.find(e => e.from === "approve" && e.to === "check")).toMatchObject({ taken: true, label: "you rejected it" });
  });

  it("a durable run's replayed steps say so, and an interrupted run's later steps are not reached", () => {
    const { resumed, interrupted } = durableEvidence as unknown as { resumed: RunRecord; interrupted: RunRecord };
    const flow = workflowFlow(resumed, routes);
    for (const id of ["extract", "formula", "write"]) expect(node(flow, id)).toMatchObject({ state: "done", stateNote: "Replayed from the journal" });
    expect(node(flow, "note").stateNote).toBeUndefined();
    const cut = workflowFlow(interrupted, routes);
    expect(state(cut, "note")).toBe("stopped");
    expect(state(cut, "check")).toBe("not_reached");
  });
});

describe("a live run", () => {
  it("is read again while it runs: the running stage has no time, later steps are not started and their arrows undecided", () => {
    const flow = workflowFlow(live[1]!, routes);
    expect(flow.mode).toBe("live");
    expect(node(flow, "formula")).toMatchObject({ state: "running" });
    expect(node(flow, "formula").figures).toBeUndefined();
    for (const id of ["gate-2", "write", "gate-3", "check"]) expect(state(flow, id)).toBe("not_started");
    expect(flow.edges.find(e => e.from === "formula")!.taken).toBeNull();
  });

  it("left running by a lab that stopped (lab-59e): recorded, the stage that was going stopped with its outcome not known", () => {
    const flow = workflowFlow({ ...live[1]!, left_running: true }, routes);
    expect(flow.mode).toBe("recorded");
    expect(node(flow, "formula")).toMatchObject({ state: "stopped", stateNote: "Outcome not known: the lab stopped while it ran" });
    for (const id of ["gate-2", "write", "gate-3", "check"]) expect(state(flow, id)).toBe("not_reached");
    expect(flow.nodes.some(n => n.state === "running")).toBe(false);
  });

  it("grows one poll at a time without moving a box already drawn", () => {
    let before: ReturnType<typeof layoutFlow> | null = null;
    for (const record of live) {
      const flow = workflowFlow(record, routes);
      const now = layoutFlow(flow.nodes, flow.edges);
      if (before) for (const [id, at] of Object.entries(before.place)) expect(now.place[id], id).toEqual(at);
      before = now;
    }
    expect(workflowFlow(live.at(-1)!, routes).mode).toBe("recorded");
  });

  it("an evaluator's next round is appended below the rounds already drawn", () => {
    const run = runs.evaluator!;
    const stages = run.workflow!.stages;
    const growing = stages.map((_, i) => ({ ...run, state: "running", check: null, totals: undefined,
      workflow: { ...run.workflow!, stages: stages.slice(0, i + 1).map((s, j) => j === i ? { ...s, state: "running" as const, ended_ms: null } : s) } }) as RunRecord);
    let before: ReturnType<typeof layoutFlow> | null = null;
    for (const record of growing) {
      const flow = workflowFlow(record, routes);
      const now = layoutFlow(flow.nodes, flow.edges);
      if (before) for (const [id, at] of Object.entries(before.place)) if (id !== "check") expect(now.place[id], id).toEqual(at);
      before = now;
    }
  });
});
