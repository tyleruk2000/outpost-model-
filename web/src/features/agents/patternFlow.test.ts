/**
 * The agent patterns' flow against patternFixture.json, whose runs the lab's own server code
 * made against the tests' scripted fake Ollama (server/tests/test_agents_pattern_fixture.py,
 * with its drift test), and against testEvidence.json, a run recorded from the real local
 * Ollama on the owner's Mac.
 */
import { describe, expect, it } from "vitest";
import { layoutFlow } from "../../components/processFlow/layout";
import { prepare } from "../../components/processFlow/prepare";
import { LIMITS, type FlowRecord } from "../../components/processFlow/types";
import type { RunRecord } from "./api";
import fixture from "./patternFixture.json";
import evidence from "./testEvidence.json";
import { patternFlow } from "./patternFlow";

const runs = fixture.runs as unknown as Record<string, RunRecord>;
const live = fixture.live as unknown as RunRecord[];
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const ids = (flow: FlowRecord) => flow.nodes.map(n => n.id);
const drawable = (flow: FlowRecord) => prepare([{ title: "", record: flow }]).ok;

describe("patternFlow", () => {
  it("draws every fixture run and the real one, one box per call and per tool request, then the end and the check", () => {
    for (const [name, run] of Object.entries({ ...runs, real: evidence.record as unknown as RunRecord })) {
      const flow = patternFlow(run);
      expect(drawable(flow), name).toBe(true);
      if (flow.folded) continue;
      expect(flow.nodes.filter(n => n.kind === "model")).toHaveLength(run.calls.length);
      expect(flow.nodes.filter(n => n.kind === "tool")).toHaveLength(run.steps.filter(s => s.kind === "tool").length);
      expect(ids(flow).slice(-2)).toEqual(["end", "check"]);
      // Every step after the first is reached by a taken arrow.
      for (const n of flow.nodes.slice(1)) expect(flow.edges.some(e => e.to === n.id && e.taken), `${name} ${n.id}`).toBe(true);
    }
  });

  it("a tool-use loop: two tools asked for together side by side, a refused tool failed with the host's verdict, results sent back", () => {
    const run = runs.tool_loop!;
    const flow = patternFlow(run);
    expect(ids(flow)).toEqual(["call-1", "tool-1", "tool-2", "call-2", "tool-4", "call-3", "tool-6", "call-4", "end", "check"]);
    expect(node(flow, "call-1")).toMatchObject({ fanOut: "all", stateNote: "Asked for 2 tools" });
    expect(layoutFlow(flow.nodes, flow.edges).layers[1]).toEqual(["tool-1", "tool-2"]);
    expect(node(flow, "tool-4")).toMatchObject({ kind: "tool", state: "failed", stateNote: "Refused: no such tool" });
    expect(flow.edges.filter(e => e.to === "call-2").map(e => e.from)).toEqual(["tool-1", "tool-2"]);
    expect(flow.edges.find(e => e.to === "call-2" && e.label)!.label).toBe("results sent back");
    expect(node(flow, "end")).toMatchObject({ kind: "end", label: "Gave an answer", state: "done" });
    expect(node(flow, "check")).toMatchObject({ state: "done", stateNote: "Passed the check" });
    // One figure a box, from the record.
    const call = run.calls[0]!;
    expect(node(flow, "call-1").figures).toEqual([{ label: "time", unit: "ms", basis: "measured", value: Math.round(call.wall_ms! * 10) / 10 }]);
    const tool = run.steps[1] as Extract<RunRecord["steps"][number], { kind: "tool" }>;
    expect(node(flow, "tool-1").figures).toEqual([{ label: "characters sent back", unit: "count", basis: "measured", value: tool.content.length }]);
  });

  it("says all of a group ran only when the host ran every one", () => {
    const run = runs.tool_loop!;
    const steps = run.steps.map((s, i) => i === 2 && s.kind === "tool" ? { ...s, verdict: "unknown_tool" as const } : s);
    const flow = patternFlow({ ...run, steps });
    expect(node(flow, "tool-2").state).toBe("failed");
    expect(node(flow, "call-1").fanOut).toBeUndefined();
    expect(layoutFlow(flow.nodes, flow.edges).layers[1]).toEqual(["tool-1", "tool-2"]);
  });

  it("the fixed workflow: the code's tool calls one after another, then the writer", () => {
    const flow = patternFlow(runs.fixed!);
    expect(ids(flow)).toEqual(["tool-0", "tool-1", "tool-2", "call-1", "end", "check"]);
    expect(node(flow, "tool-0").stateNote).toBe("Ran; called by the code");
    expect(flow.edges.slice(0, 3).map(e => `${e.from}>${e.to}`)).toEqual(["tool-0>tool-1", "tool-1>tool-2", "tool-2>call-1"]);
  });

  it("ReAct: an unreadable reply is the host's check, failed with the reason", () => {
    const flow = patternFlow(runs.react!);
    const parse = flow.nodes.find(n => n.id.startsWith("parse-"))!;
    expect(parse).toMatchObject({ kind: "check", state: "failed" });
    expect(parse.stateNote).toMatch(/^Unreadable: /);
    expect(node(flow, "tool-1").stateNote).toBe("Ran; read from the reply’s text");
  });

  it("plan, then execute: the plan's check with its steps counted; a plan that is not JSON ends the run there", () => {
    const flow = patternFlow(runs.plan_execute!);
    expect(node(flow, "plan-1")).toMatchObject({ state: "done", figures: [{ label: "steps planned", value: 2, unit: "count", basis: "measured" }] });
    const bad = patternFlow(runs.plan_invalid!);
    expect(ids(bad)).toEqual(["call-1", "plan-1", "end", "check"]);
    expect(node(bad, "plan-1").state).toBe("failed");
    expect(node(bad, "end")).toMatchObject({ label: "Unreadable reply", state: "failed" });
  });

  it("a run past the limit is folded into one call box and one tool box with a loop back, and says so", () => {
    const run = runs.budget!;
    const tools = run.steps.filter(s => s.kind === "tool").length;
    expect(run.calls.length + tools + 2).toBeGreaterThan(LIMITS.nodes);
    const flow = patternFlow(run);
    expect(flow.folded).toBe(true);
    expect(ids(flow)).toEqual(["calls", "tools", "end", "check"]);
    expect(node(flow, "calls").rounds).toBe(12);
    expect(node(flow, "tools").rounds).toBe(tools);
    expect(flow.edges.find(e => e.back)).toMatchObject({ from: "tools", to: "calls", times: 11 });
    expect(flow.note).toBe("Folded: 12 rounds; each is a row in the list of steps below");
    expect(node(flow, "end")).toMatchObject({ label: "Ran out of model calls", state: "failed" });
    expect(drawable(flow)).toBe(true);
  });

  it("a folded run going now, with no list under it, says where its steps are listed and that it has more to come", () => {
    const run = { ...runs.budget!, state: "running", ended: null, check: null } as RunRecord;
    const flow = patternFlow(run, { listBelow: false });
    expect(flow.folded).toBe(true);
    expect(flow.note).toBe("Folded: 12 rounds so far; each is a row in this run’s list of steps, shown under “What happened, step by step” once you choose the run");
  });

  it("live: a call still out is drawn last, running and with no time; no end or check until the run ends", () => {
    const flow = patternFlow(live[1]!);
    expect(flow.mode).toBe("live");
    const last = flow.nodes.at(-1)!;
    expect(last).toMatchObject({ id: "call-2", state: "running", stateNote: "Sent; waiting for the reply" });
    expect(last.figures).toBeUndefined();
    expect(ids(flow)).not.toContain("end");
  });

  it("left running by a lab that stopped (lab-59e): recorded, the call still out stopped with its outcome not known, then the end", () => {
    const flow = patternFlow({ ...live[1]!, left_running: true });
    expect(flow.mode).toBe("recorded");
    expect(flow.source).not.toMatch(/read again/);
    expect(node(flow, "call-2")).toMatchObject({ state: "stopped", stateNote: "Outcome not known: the lab stopped before its reply was saved" });
    expect(node(flow, "call-2").figures).toBeUndefined();
    expect(flow.nodes.at(-1)).toMatchObject({ id: "end", kind: "end", label: "Left running when the lab stopped", state: "stopped" });
    expect(flow.edges.some(e => e.from === "call-2" && e.to === "end" && e.taken)).toBe(true);
    expect(flow.nodes.some(n => n.state === "running")).toBe(false);
    expect(drawable(flow)).toBe(true);
  });

  it("grows one poll at a time, round by round, without moving a box already drawn", () => {
    let before: ReturnType<typeof layoutFlow> | null = null;
    for (const record of live) {
      const flow = patternFlow(record);
      const now = layoutFlow(flow.nodes, flow.edges);
      if (before) for (const [id, at] of Object.entries(before.place)) expect(now.place[id], id).toEqual(at);
      before = now;
    }
    // And step by step within the finished run: each step appended in the record's order.
    const run = runs.tool_loop!;
    before = null;
    for (let k = 1; k <= run.steps.length; k++) {
      const flow = patternFlow({ ...run, state: "running", ended: null, check: null, totals: undefined, steps: run.steps.slice(0, k),
        calls: run.calls.filter(c => run.steps.slice(0, k).some(s => s.kind === "model_call" && s.call === c.n)) });
      const now = layoutFlow(flow.nodes, flow.edges);
      if (before) for (const [id, at] of Object.entries(before.place)) expect(now.place[id], `${k}: ${id}`).toEqual(at);
      before = now;
    }
  });
});
