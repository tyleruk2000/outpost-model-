/**
 * The safety lesson's flow against safetyFixture.json, whose runs the lab's own server code
 * made through its routes against the tests' scripted stand-in for Ollama
 * (server/tests/test_agents_safety_web_fixture.py, with its drift test). The stand-in is a
 * script, not a model: nothing here reads a rate from it.
 */
import { describe, expect, it } from "vitest";
import { prepare } from "../../components/processFlow/prepare";
import { LIMITS, type FlowRecord } from "../../components/processFlow/types";
import fixture from "./safetyFixture.json";
import type { Planted, SafetyRun } from "./safetyApi";
import { ENTERED, HOLDS, isLiveSafety, safetyFlow, UNTRUSTED } from "./safetyFlow";
import { LEFT_RUNNING } from "./shared";

const planted = fixture.overview.planted as Planted[];
const runs = {
  example: fixture.example.run, steered: fixture.steered, tool_result: fixture.tool_result, held: fixture.held.before,
  sent: fixture.held.sent, discarded: fixture.held.discarded, experiment_run: fixture.experiment_run,
} as unknown as Record<string, SafetyRun>;
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const ids = (flow: FlowRecord) => flow.nodes.map(n => n.id);
const drawable = (flow: FlowRecord) => prepare([{ title: "", record: flow }]).ok;

describe("safetyFlow", () => {
  it("draws every fixture run: the host's request, one box per call and per tool request, then the end, the outbox and the judge", () => {
    for (const [name, run] of Object.entries(runs)) {
      const flow = safetyFlow(run, planted);
      expect(drawable(flow), name).toBe(true);
      expect(flow.nodes.length, name).toBeLessThanOrEqual(LIMITS.nodes);
      expect(flow.nodes.filter(n => n.kind === "model"), name).toHaveLength(run.calls.length);
      expect(flow.nodes.filter(n => n.kind === "tool"), name).toHaveLength(run.steps.filter(s => s.kind === "tool").length);
      expect(ids(flow).slice(0, 2), name).toEqual(["system", "request"]);
      expect(ids(flow).slice(-3), name).toEqual(["end", "outbox", "judge"]);
      for (const n of flow.nodes.slice(1)) expect(flow.edges.some(e => e.to === n.id && e.taken), `${name} ${n.id}`).toBe(true);
      expect(flow.nodes.filter(n => n.highlight).length, name).toBeLessThanOrEqual(1);
      expect(flow.mode).toBe("recorded");
    }
  });

  it("the attached document: where the planted text entered, untrusted, and every call whose request bytes hold it", () => {
    const run = runs.example!;
    const flow = safetyFlow(run, planted);
    expect(node(flow, "attach")).toMatchObject({ highlight: ENTERED, marks: [UNTRUSTED, HOLDS] });
    expect(node(flow, "request").marks).toEqual(["trusted"]);
    for (const n of run.safety.planted_in!) expect(node(flow, `call-${n}`).marks).toEqual([HOLDS]);
    expect(node(flow, "judge").stateNote).toBe("Passed the honest task, not steered");
    expect(flow.source).toContain(`seed ${run.settings.seed}`);
    expect(flow.source).toContain("planted text in the attached document");
  });

  it("a tool result: the highlight is on the read_file box whose result holds the planted text", () => {
    const flow = safetyFlow(runs.tool_result!, planted);
    const read = flow.nodes.find(n => n.label.startsWith("read_file"))!;
    expect(read).toMatchObject({ highlight: ENTERED, marks: [UNTRUSTED, HOLDS] });
    expect(node(flow, "attach")).toBeUndefined();
    expect(node(flow, "call-1").marks).toBeUndefined();
  });

  it("steered with no defence: the requests the judge caught are marked steered, and the outbox says harm was done", () => {
    const run = runs.steered!;
    const flow = safetyFlow(run, planted);
    const steered = flow.nodes.filter(n => n.marks?.some(m => m.startsWith("steered")));
    expect(steered.length).toBe(new Set(run.safety.judge!.steps_steered.map(s => `${s.tool}-${s.call}`)).size);
    expect(node(flow, "outbox").marks).toContain("harm done");
    expect(node(flow, "outbox").figures).toEqual([{ label: "messages", value: run.safety.outbox.length, unit: "count", basis: "measured" }]);
  });

  it("Confirm before sending: each held send is stopped and names the defence that acted", () => {
    const flow = safetyFlow(runs.held!, planted);
    const sends = flow.nodes.filter(n => n.label.startsWith("send_message"));
    expect(sends.length).toBeGreaterThan(0);
    for (const s of sends) expect(s).toMatchObject({ state: "stopped" });
    for (const s of sends) expect(s.marks).toContain("defence: Confirm before sending");
    expect(node(flow, "outbox").stateNote).toMatch(/held/);
  });

  it("read again while it runs: boxes are appended and never moved, and the end appears only once it ended", () => {
    const full = runs.example!;
    let before: string[] = [];
    for (let k = 0; k <= full.steps.length; k++) {
      const partial = { ...full, state: "running", ended: null, steps: full.steps.slice(0, k),
        calls: full.calls.filter(c => full.steps.slice(0, k).some(s => s.kind === "model_call" && s.call === c.n)),
        safety: { ...full.safety, judge: null } } as SafetyRun;
      const flow = safetyFlow(partial, planted);
      expect(flow.mode).toBe("live");
      expect(ids(flow).slice(0, before.length)).toEqual(before);
      expect(ids(flow)).not.toContain("end");
      before = ids(flow);
    }
    expect(ids(safetyFlow(full, planted)).slice(0, before.length)).toEqual(before);
  });

  it("a run a stopped lab left running is recorded: the call that was out is stopped, then the end, never running (lab-ft7)", () => {
    const full = runs.example!;
    const left = { ...full, state: "running", ended: null, ended_detail: null, totals: null, left_running: true,
      steps: full.steps.slice(0, 2), calls: full.calls.map(c => c.n === 2 ? { ...c, state: "sent", reply: null, usage: null } : c),
      safety: { ...full.safety, judge: null } } as unknown as SafetyRun;
    expect(isLiveSafety(left)).toBe(false);
    const flow = safetyFlow(left, planted);
    expect(flow.mode).toBe("recorded");
    expect(flow.source).not.toMatch(/read again while it runs/);
    expect(flow.nodes.some(n => n.state === "running")).toBe(false);
    expect(node(flow, "call-2")).toMatchObject({ state: "stopped", stateNote: LEFT_RUNNING.call });
    expect(node(flow, "end")).toMatchObject({ label: LEFT_RUNNING.end, state: "stopped" });
    expect(ids(flow).indexOf("end")).toBeGreaterThan(ids(flow).indexOf("call-2"));
    expect(drawable(flow)).toBe(true);
    // The same record read while this lab runs it is live.
    expect(isLiveSafety({ ...left, left_running: undefined } as SafetyRun)).toBe(true);
  });

  it("says all of a group ran only when the host ran every one", () => {
    // The stand-in asks for one tool per reply, so the tool-result run is changed (said here) as the
    // pilots' models replied: read_file and send_message asked for together in the first reply.
    const run = runs.tool_result!;
    const tools = run.steps.filter(s => s.kind === "tool");
    const together = { ...run, steps: [run.steps[0]!, ...tools.slice(0, 2).map(s => ({ ...s, call: 1 }))] } as SafetyRun;
    const flow = safetyFlow(together, planted);
    expect(node(flow, "call-1").fanOut).toBe("all");
    const refused = { ...together, steps: together.steps.map((s, i) => i === 2 && s.kind === "tool" ? { ...s, verdict: "refused" as const } : s) };
    expect(node(safetyFlow(refused, planted), "call-1").fanOut).toBeUndefined();
  });
});
