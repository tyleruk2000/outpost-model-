/**
 * The gateway request's flow against gatewayFixture.json, whose lines the lab's own server
 * code wrote (server/tests/test_gateway_fixture.py, with its drift test). `flow_lines` holds
 * the paths the tab's worked example does not take: full, an attempt the lab refused, an
 * injected one, a time limit, the cache off and damaged, and a limit for want of a bucket.
 */
import { describe, expect, it } from "vitest";
import { prepare } from "../../components/processFlow/prepare";
import type { FlowRecord } from "../../components/processFlow/types";
import fixture from "./gatewayFixture.json";
import type { LogLine, Outcome } from "./gatewayApi";
import { END_BOXES, gatewayFlow } from "./gatewayFlow";
import { ATTEMPT_WORDS } from "./gatewayWords";

const flows = fixture.flow_lines as unknown as Record<string, LogLine>;
const lines: LogLine[] = [...(fixture.requests.requests as unknown as LogLine[]), ...Object.values(flows)];
const byOutcome = (outcome: Outcome) => lines.find(l => l.outcome === outcome)!;
const states = (flow: FlowRecord) => Object.fromEntries(flow.nodes.map(n => [n.id, n.state]));
const note = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)?.stateNote;
const figure = (flow: FlowRecord, id: string, label: string) => flow.nodes.find(n => n.id === id)?.figures?.find(f => f.label.startsWith(label))?.value;
const taken = (flow: FlowRecord) => flow.edges.filter(e => e.taken).map(e => `${e.from}>${e.to}`);

describe("gatewayFlow", () => {
  it("has an end box for every outcome the server has, and no other", () => {
    expect(Object.keys(END_BOXES).sort()).toEqual([...fixture.overview.outcomes].sort());
  });

  it("draws every line in the fixture, every outcome among them, as a path ending at its own end box", () => {
    expect(new Set(lines.map(l => l.outcome))).toEqual(new Set(fixture.overview.outcomes));
    for (const line of lines) {
      const flow = gatewayFlow(line);
      const prepared = prepare([{ title: "", record: flow }]);
      expect(prepared.ok, `${line.id} ${line.outcome}`).toBe(true);
      const end = END_BOXES[line.outcome];
      // Exactly one end box, the outcome's, reached by a taken edge.
      expect(flow.nodes.filter(n => n.kind === "end").map(n => n.id)).toEqual([end.id]);
      expect(flow.edges.some(e => e.to === end.id && e.taken), line.id).toBe(true);
      // The taken edges form one path from the first step.
      const path = flow.edges.filter(e => e.taken);
      for (const e of path) expect(e.from === "check" || path.some(p => p.to === e.from), `${line.id}: ${e.from} reached`).toBe(true);
      // Nothing after the end is reached; nothing is shown as skipped that the code did not reach.
      for (const e of flow.edges.filter(x => !x.taken)) {
        const to = flow.nodes.find(n => n.id === e.to)!;
        if (!path.some(p => p.to === to.id)) expect(["not_reached", "done", "failed"]).toContain(to.state);
      }
      expect(flow.source).toContain(`Request ${line.id}, logged`);
    }
  });

  it("a hit stops at the cache: the attempts are not reached, and its edge goes past them to the answer", () => {
    const flow = gatewayFlow(byOutcome("cached"));
    expect(states(flow)).toMatchObject({ check: "done", limit: "done", cache: "done", room: "not_reached", attempt1: "not_reached", answer: "done" });
    expect(note(flow, "cache")).toBe("Hit");
    expect(note(flow, "answer")).toBe("From the cache");
    expect(taken(flow)).toEqual(["check>limit", "limit>cache", "cache>answer", "answer>answer_check"]);
    const layout = prepare([{ title: "", record: flow }]);
    expect(layout.ok && layout.lanes[0]!.layout!.passes.length).toBe(2);
  });

  it("a miss goes through every step to one attempt and the answer, checked", () => {
    const flow = gatewayFlow(lines.find(l => l.outcome === "answered" && l.cache === "miss" && l.check)!);
    expect(states(flow)).toEqual({ check: "done", limit: "done", cache: "done", room: "done", attempt1: "done", answer: "done", answer_check: "done" });
    expect(note(flow, "cache")).toBe("Miss");
    expect(note(flow, "answer_check")).toMatch(/^Passed: the reply must contain 24$/);
  });

  it("a limited request stops at the second box with its permits, and says why when no bucket was kept", () => {
    const limited = byOutcome("limited");
    const flow = gatewayFlow(limited);
    expect(states(flow)).toMatchObject({ check: "done", limit: "failed", cache: "not_reached", room: "not_reached", attempt1: "not_reached", limited: "failed" });
    expect(note(flow, "limit")).toBe(`429, retry after ${limited.retry_after} s`);
    expect(figure(flow, "limit", "permits after")).toBe(limited.bucket!.after);
    const callers = gatewayFlow(flows.limited_callers!);
    expect(note(callers, "limit")).toBe("429, the gateway keeps no more callers’ buckets");
    expect(callers.edges.find(e => e.to === "limited")!.label).toBe("no bucket for this caller");
  });

  it("a fallback shows two attempts, the first failed, with the time it cost", () => {
    const line = byOutcome("answered_by_fallback");
    const flow = gatewayFlow(line);
    expect(states(flow)).toMatchObject({ attempt1: "failed", attempt2: "done", answer: "done" });
    expect(note(flow, "answer")).toBe("By the fallback model");
    const first = line.attempts[0]!;
    expect(figure(flow, "attempt1", "time")).toBeCloseTo(first.ended_ms - first.started_ms, 5);
    // In words, not the server's code word ("timed_out").
    expect(flow.edges.find(e => e.to === "attempt2")!.label).toBe(`${ATTEMPT_WORDS[first.ended].toLowerCase()}: trying the fallback`);
    expect(flow.edges.find(e => e.to === "attempt2")!.label).not.toMatch(/_/);
  });

  it("times an attempt from its two clock readings: a lab-refused attempt has no wall_ms, an injected one a wall_ms of 0", () => {
    const refused = flows.refused_by_lab!;
    expect("wall_ms" in refused.attempts[0]!).toBe(false);
    const flow = gatewayFlow(refused);
    expect(states(flow)).toMatchObject({ attempt1: "failed", failed: "failed" });
    expect(note(flow, "attempt1")).toBe("Refused by the lab before sending: Ollama’s cloud features are not attested off");
    expect(figure(flow, "attempt1", "time")).toBeCloseTo(refused.attempts[0]!.ended_ms - refused.attempts[0]!.started_ms, 5);
    const injected = flows.injected!;
    expect(injected.attempts[0]!.wall_ms).toBe(0);
    const iflow = gatewayFlow(injected);
    expect(note(iflow, "attempt1")).toBe("The lab refused this attempt itself (the experiment’s planted failure)");
    expect(figure(iflow, "attempt1", "time")).toBeCloseTo(injected.attempts[0]!.ended_ms - injected.attempts[0]!.started_ms, 5);
    expect(states(iflow)).toMatchObject({ attempt1: "failed", attempt2: "done", answer: "done" });
  });

  it("a cache that is off, damaged or skipped is skipped (reached, not run), not 'not reached'", () => {
    expect(gatewayFlow(flows.cache_off!).nodes.find(n => n.id === "cache")).toMatchObject({ state: "skipped", stateNote: "Not looked up" });
    expect(gatewayFlow(flows.cache_damaged!).nodes.find(n => n.id === "cache")).toMatchObject({ state: "skipped", stateNote: "Not used: the cache's index is damaged" });
    expect(gatewayFlow(lines.find(l => l.cache === "skip")!).nodes.find(n => n.id === "cache")!.state).toBe("skipped");
  });

  it("an experiment's request that takes no permit skips the limit", () => {
    const flow = gatewayFlow(flows.timed_out!);
    expect(flows.timed_out!.bucket).toBeNull();
    expect(flow.nodes.find(n => n.id === "limit")).toMatchObject({ state: "skipped", stateNote: "This experiment takes no permit" });
    expect(states(flow)).toMatchObject({ attempt1: "failed", timed_out: "failed" });
  });

  it("full stops at the room with Ollama; a refused request at the check, with nothing after it reached", () => {
    const full = gatewayFlow(flows.full!);
    expect(states(full)).toMatchObject({ cache: "done", room: "failed", attempt1: "not_reached", full: "failed" });
    expect(note(full, "room")).toBe("503, the gateway is full");
    const refused = gatewayFlow(byOutcome("refused_request"));
    expect(states(refused)).toMatchObject({ check: "failed", limit: "not_reached", cache: "not_reached", room: "not_reached", attempt1: "not_reached", refused: "failed" });
    expect(refused.nodes.find(n => n.id === "check")!.fanOut).toBe("one");
  });

  it("totals the gateway's time, the steps' times added up and the remainder, both worked out", () => {
    const line = byOutcome("answered_by_fallback");
    const flow = gatewayFlow(line);
    const steps = (line.check_ms ?? 0) + (line.lookup_ms ?? 0) + line.attempts.reduce((s, a) => s + a.ended_ms - a.started_ms, 0);
    expect(flow.total![0]).toEqual({ label: "time in the gateway", value: line.gateway_ms, unit: "ms", basis: "measured" });
    expect(flow.total![1]!.value).toBeCloseTo(steps, 5);
    expect(flow.total![1]!.basis).toBe("worked_out");
    expect(flow.total![2]!.basis).toBe("worked_out");
    const negative = gatewayFlow({ ...line, gateway_ms: steps - 0.2 });
    expect(negative.total![2]).toMatchObject({ value: null, text: "under 0.5 ms" });
  });

  it("with one figure a box (the tab): each step's own time, the permits left on the limit, the gateway's time as the total", () => {
    const miss = lines.find(l => l.outcome === "answered" && l.cache === "miss")!;
    const flow = gatewayFlow(miss, { figures: "time" });
    const fig = (id: string) => flow.nodes.find(n => n.id === id)!.figures;
    expect(fig("check")).toEqual([{ label: "time", value: miss.check_ms, unit: "ms", basis: "measured" }]);
    expect(fig("limit")).toEqual([{ label: `permits left (of ${miss.bucket!.capacity})`, value: miss.bucket!.after, unit: "permits", basis: "measured" }]);
    expect(fig("cache")).toEqual([{ label: "time", value: miss.lookup_ms, unit: "ms", basis: "measured" }]);
    const a = miss.attempts[0]!;
    expect(fig("attempt1")).toEqual([{ label: "time", value: Math.round((a.ended_ms - a.started_ms) * 10) / 10, unit: "ms", basis: "measured" }]);
    expect(fig("room")).toBeUndefined();
    expect(fig("answer")).toBeUndefined();
    expect(flow.total).toEqual([{ label: "time in the gateway", value: miss.gateway_ms, unit: "ms", basis: "measured" }]);
    // A hit's flow: the lookup's time, then nothing on the attempts it never reached.
    const hit = gatewayFlow(byOutcome("cached"), { figures: "time" });
    expect(hit.nodes.find(n => n.id === "attempt1")!.figures).toBeUndefined();
    // A cache not looked in carries no "not recorded" time.
    const off = gatewayFlow(flows.cache_off!, { figures: "time" });
    expect(off.nodes.find(n => n.id === "cache")!.figures).toBeUndefined();
  });

  it("without figures carries states and words only", () => {
    const flow = gatewayFlow(byOutcome("answered_by_fallback"), { figures: false });
    expect(flow.nodes.every(n => !n.figures)).toBe(true);
    expect(flow.total).toBeUndefined();
    expect(flow.note).toBeUndefined();
  });
});
