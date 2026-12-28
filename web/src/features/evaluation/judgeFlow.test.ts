/**
 * The judge run's flow against evaluationFixture.json, made by the lab's own server code
 * through its routes against the tests' scripted stand-in for Ollama
 * (server/tests/test_evaluation_fixture.py): none of its verdicts or counts is a real model's.
 */
import { describe, expect, it } from "vitest";
import { prepare } from "../../components/processFlow/prepare";
import type { FlowRecord } from "../../components/processFlow/types";
import type { PlanSummary, RunView } from "./evaluationApi";
import fixture from "./evaluationFixture.json";
import { JUDGE_BOX_IDS, judgePlanFlow, judgeRunFlow } from "./judgeFlow";

expect(fixture.real_model).toBe(false);
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const value = (flow: FlowRecord, id: string, label: string) => node(flow, id).figures?.find(f => f.label === label)?.value;
const drawable = (flow: FlowRecord) => prepare([{ title: "", record: flow }]).ok;
const run = fixture.judge_run as unknown as RunView;

describe("judgePlanFlow", () => {
  it("draws the judge plan before anything is sent, every figure the plan's own", () => {
    const plan = fixture.judge_plan as unknown as PlanSummary;
    const flow = judgePlanFlow(plan);
    expect(flow.mode).toBe("plan");
    expect(flow.nodes.map(n => n.id)).toEqual([...JUDGE_BOX_IDS]);
    expect(flow.nodes.every(n => n.state === "not_started")).toBe(true);
    expect(value(flow, "plan", "replies chosen")).toBe(10);
    expect(value(flow, "plan", "calls planned")).toBe(plan.calls);
    expect(value(flow, "send", "to send")).toBe(plan.to_send);
    expect(flow.edges.every(e => e.taken === null)).toBe(true);
    expect(drawable(flow)).toBe(true);
  });

  it("a refused plan stops at its first box and reaches nothing else", () => {
    const plan = { ...(fixture.judge_plan as unknown as PlanSummary), refusals: [{ field: "model", message: "no" }] };
    const flow = judgePlanFlow(plan);
    expect(node(flow, "plan").state).toBe("failed");
    expect(flow.nodes.slice(1).every(n => n.state === "not_reached")).toBe(true);
    expect(drawable(flow)).toBe(true);
  });
});

describe("judgeRunFlow", () => {
  it("draws an ended judge run from its record: calls sent, verdicts read, the comparison done", () => {
    const flow = judgeRunFlow(run);
    expect(flow.mode).toBe("recorded");
    expect(node(flow, "compare").state).toBe("done");
    expect(value(flow, "send", "calls sent")).toBe(72);
    expect(value(flow, "saved", "answered from the saved replies")).toBe(0);
    expect(value(flow, "read", "verdicts read")).toBe(72);
    const pairsWithoutChoice = run.lines.filter(l => (l as { order?: string | null }).order != null && (l as { choice?: string | null }).choice == null).length;
    const noVerdict = run.lines.filter(l => (l as { order?: string | null }).order == null && (l as { verdict?: string }).verdict === "no-verdict").length;
    expect(value(flow, "read", "no verdict or no choice")).toBe(pairsWithoutChoice + noVerdict);
    expect(value(flow, "compare", "judged replies with a verdict")).toBe(10);
    expect(flow.edges.find(e => e.from === "saved" && e.to === "read")!.taken).toBe(false);
    expect(drawable(flow)).toBe(true);
  });

  it("a judge run going is live, its comparison not started and given no figure", () => {
    const flow = judgeRunFlow({ ...run, state: "running" });
    expect(flow.mode).toBe("live");
    expect(node(flow, "send").state).toBe("running");
    expect(node(flow, "compare").state).toBe("not_started");
    expect(node(flow, "compare").figures).toBeUndefined();
    expect(drawable(flow)).toBe(true);
  });
});
