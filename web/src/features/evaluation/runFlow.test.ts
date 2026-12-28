/**
 * The run's flow against evaluationFixture.json, every reply of which the lab's own server
 * code made through its routes against the tests' scripted stand-in for Ollama
 * (server/tests/test_evaluation_fixture.py, with its drift test): none of its replies, counts
 * or times is a real model's.
 */
import { describe, expect, it } from "vitest";
import { layoutFlow } from "../../components/processFlow/layout";
import { prepare } from "../../components/processFlow/prepare";
import type { FlowRecord } from "../../components/processFlow/types";
import { fanOutWords, STATE_WORDS } from "../../components/processFlow/words";
import type { PlanSummary, Report, RunView } from "./evaluationApi";
import fixture from "./evaluationFixture.json";
import { BOX_IDS, finishedCases, planFlow, runFlow } from "./runFlow";

expect(fixture.real_model).toBe(false);
const run = (name: keyof typeof fixture) => fixture[name] as unknown as RunView;
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const figure = (flow: FlowRecord, id: string) => node(flow, id).figures?.[0]?.value;
const drawable = (flow: FlowRecord) => prepare([{ title: "", record: flow }]).ok;

describe("planFlow", () => {
  it("draws a plan before anything is sent, every figure the plan's own", () => {
    const plan = fixture.plan as unknown as PlanSummary;
    const flow = planFlow(plan);
    expect(flow.mode).toBe("plan");
    expect(flow.nodes.map(n => n.id)).toEqual([...BOX_IDS]);
    expect(flow.nodes.every(n => n.state === "not_started")).toBe(true);
    expect([figure(flow, "plan"), figure(flow, "saved"), figure(flow, "send")]).toEqual([plan.calls, plan.saved, plan.to_send]);
    expect(flow.nodes.flatMap(n => n.figures ?? []).every(f => f.basis === "planned")).toBe(true);
    expect(flow.edges.every(e => e.taken === null)).toBe(true);
    expect(drawable(flow)).toBe(true);
  });

  it("a refused plan fails at the plan, and nothing after it is reached", () => {
    const flow = planFlow(fixture.plan_over_limit as unknown as PlanSummary);
    expect(node(flow, "plan")).toMatchObject({ state: "failed", stateNote: "Refused: one reason, listed above the Start button" });
    expect(flow.nodes.slice(1).every(n => n.state === "not_reached" && !n.figures)).toBe(true);
    expect(figure(flow, "plan")).toBe(2400);
  });
});

describe("runFlow", () => {
  it("a run going is live, with the record's counts and the report not yet read", () => {
    const going = run("run_going");
    const flow = runFlow(going);
    expect(flow.mode).toBe("live");
    expect(flow.source).toMatch(/, from its saved record, read again every 2 seconds while it runs$/);
    expect(node(flow, "send")).toMatchObject({ state: "running", figures: [{ label: "calls sent", value: going.summary.sent, unit: "count", basis: "measured" }] });
    expect(figure(flow, "saved")).toBe(going.summary.from_store);
    expect(figure(flow, "score")).toBe(going.summary.scored);
    expect(node(flow, "report")).toMatchObject({ state: "not_started" });
    expect(node(flow, "report").figures).toBeUndefined();
    expect(flow.note).toMatch(/above the core count/);
  });

  it("a complete run is recorded: every box done, and the report's figure is the server's count of finished cases", () => {
    const done = run("run_complete");
    const flow = runFlow(done);
    expect(flow.mode).toBe("recorded");
    expect(flow.nodes.every(n => n.state === "done")).toBe(true);
    // The worked-out figure equals the server's own report of the set, which had this one run.
    expect(finishedCases(done)).toBe((fixture.report as unknown as Report).finished.cases);
    expect(figure(flow, "report")).toBe(12);
    expect(node(flow, "report").figures![0]!.basis).toBe("worked_out");
    expect(flow.edges.find(e => e.from === "saved" && e.to === "score")!.taken).toBe(false);
    expect(flow.edges.find(e => e.from === "saved" && e.to === "send")!.taken).toBe(true);
    expect(flow.total![0]).toMatchObject({ unit: "s", basis: "measured" });
    expect(drawable(flow)).toBe(true);
  });

  it("stopped, resumed, failed and interrupted runs say how they ended, in the record's words", () => {
    expect(node(runFlow(run("run_stopped")), "send").state).toBe("stopped");
    const resumed = runFlow(run("run_resumed"));
    expect(figure(resumed, "saved")).toBe(3);
    expect(resumed.edges.find(e => e.from === "saved" && e.to === "score")!.taken).toBe(true);
    const failed = runFlow(run("run_failed"));
    expect(node(failed, "send")).toMatchObject({ state: "failed", stateNote: fixture.run_failed.error!.message });
    expect(node(runFlow(run("run_interrupted")), "send").stateNote).toMatch(/^The lab stopped while this run was going/);
  });

  it("a held-out run's report box is skipped: its outcomes reach the page only through the counted look", () => {
    const flow = runFlow(run("held_out_run"));
    expect(node(flow, "report")).toMatchObject({ state: "skipped" });
    expect(node(flow, "report").figures).toBeUndefined();
    expect(node(flow, "score").stateNote).toBe("Held-out outcomes are kept out of this view");
  });

  it("keeps its box ids, so a poll never moves a box, and no note repeats its box's state word", () => {
    let before: ReturnType<typeof layoutFlow> | null = null;
    for (const name of ["run_going", "run_complete"] as const) {
      const flow = runFlow(run(name));
      expect(flow.nodes.map(n => n.id)).toEqual([...BOX_IDS]);
      const now = layoutFlow(flow.nodes, flow.edges);
      if (before) for (const [id, at] of Object.entries(before.place)) expect(now.place[id], id).toEqual(at);
      before = now;
    }
    for (const name of ["run_going", "run_complete", "run_stopped", "run_failed", "run_interrupted", "held_out_run"] as const) {
      for (const n of runFlow(run(name)).nodes) {
        if (n.stateNote) expect(n.stateNote.toLowerCase(), `${name} ${n.id}`).not.toBe(STATE_WORDS[n.state].word.toLowerCase());
      }
    }
  });
});

describe("the saved replies' branch in a run", () => {
  it("never says one branch was chosen for the whole run: a resumed run took both", () => {
    const flow = runFlow(run("run_resumed"));
    expect(flow.edges.filter(e => e.from === "saved").every(e => e.taken)).toBe(true);
    expect(fanOutWords(node(flow, "saved"), flow, id => id)).toBeNull();
    // Before anything is sent, each call takes one of the two.
    const plan = planFlow(fixture.plan as unknown as PlanSummary);
    expect(fanOutWords(node(plan, "saved"), plan, id => id)).toBe("One of these is chosen");
  });
});

it("a failed run fails at the call to Ollama only: the steps after it stopped, they did not fail", () => {
  const flow = runFlow(run("run_failed"));
  expect(node(flow, "send").state).toBe("failed");
  expect([node(flow, "saved").state, node(flow, "score").state]).toEqual(["stopped", "stopped"]);
});
