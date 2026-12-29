/**
 * The MCP tab's flows against mcpFixture.json and mcpFlowFixture.json, whose runs the lab's
 * own server code made against the tests' scripted fake Ollama
 * (server/tests/test_agents_mcp_fixture.py and test_agents_mcp_flow_fixture.py, each with its
 * drift test). The fake's token counts are not a real model's; nothing here reads them.
 */
import { describe, expect, it } from "vitest";
import { layoutFlow } from "../../components/processFlow/layout";
import { prepare } from "../../components/processFlow/prepare";
import type { FlowRecord } from "../../components/processFlow/types";
import type { RunSummary } from "./api";
import type { McpMethod, McpRecord } from "./mcpApi";
import fixture from "./mcpFixture.json";
import flows from "./mcpFlowFixture.json";
import { mcpFlow, mcpPair, partnerDiffers, partnerOf } from "./mcpFlow";

const runs = fixture.runs as unknown as Record<string, McpRecord>;
const both = flows.both as unknown as Record<McpMethod, McpRecord>;
const refusals = flows.refusals as unknown as Record<McpMethod, McpRecord>;
const live = flows.live as unknown as { active: { group: string; current: string }; record: McpRecord }[];
const summaries = flows.summaries as unknown as RunSummary[];
const methods = flows.methods as Record<McpMethod, { title: string }>;
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const ids = (flow: FlowRecord) => flow.nodes.map(n => n.id);
const exchange = (run: McpRecord, n: number) => run.mcp!.exchanges.find(e => e.n === n)!;

describe("mcpFlow", () => {
  it("draws every fixture run: the listing first, one box a model call, then the end and the check", () => {
    for (const [name, run] of Object.entries({ ...runs, ...Object.fromEntries(Object.entries(both).map(([k, v]) => [`both_${k}`, v])),
      ...Object.fromEntries(Object.entries(refusals).map(([k, v]) => [`refusals_${k}`, v])) })) {
      const flow = mcpFlow(run);
      expect(prepare([{ title: "", record: flow }]).ok, name).toBe(true);
      expect(ids(flow)[0], name).toBe("discover");
      expect(flow.nodes.filter(n => n.kind === "model"), name).toHaveLength(run.calls.length);
      expect(ids(flow).at(-1), name).toBe(run.check ? "check" : "end");
      for (const n of flow.nodes.slice(1)) expect(flow.edges.some(e => e.to === n.id && e.taken), `${name} ${n.id}`).toBe(true);
      // Tool calls: one box a tool request. Code mode: one box for each program's tool calls.
      const tools = run.steps.filter(s => s.kind === "tool");
      if (run.pattern === "tool_loop") expect(flow.nodes.filter(n => n.kind === "tool").length, name).toBe(tools.length + 1);
      else expect(Object.values(flow.boxes).reduce((t, b) => t + (b.kind === "program_tools" ? b.steps.length : 0), 0), name).toBe(tools.length);
    }
  });

  it("tool calls on best-run: the requests of one reply side by side, each with its tools/call's time, results sent back", () => {
    const run = both.tool_loop;
    const flow = mcpFlow(run);
    expect(ids(flow)).toEqual(["discover", "call-1", "tool-1", "tool-2", "call-2", "tool-4", "tool-5", "tool-6", "call-3", "end", "check"]);
    expect(layoutFlow(flow.nodes, flow.edges).layers.map(l => l.length)).toEqual([1, 1, 2, 1, 3, 1, 1, 1]);
    expect(node(flow, "discover")).toMatchObject({ state: "done", stateNote: "tools/list: 4 tools listed",
      figures: [{ label: "time", unit: "ms", basis: "measured", value: Math.round(exchange(run, 1).ms * 10) / 10 }] });
    expect(node(flow, "call-1")).toMatchObject({ label: "Call 1", fanOut: "all", stateNote: "Asked for 2 tools",
      figures: [{ label: "time", value: Math.round(run.calls[0]!.wall_ms! * 10) / 10 }] });
    const step = run.steps[1] as { mcp: number };
    expect(node(flow, "tool-1")).toMatchObject({ label: "list_datasets({})", state: "done", stateNote: "Ran",
      figures: [{ label: "time", basis: "measured", value: Math.round(exchange(run, step.mcp).ms * 10) / 10 }] });
    expect(flow.edges.filter(e => e.to === "call-2").map(e => [e.from, e.label])).toEqual([["tool-1", "results sent back"], ["tool-2", undefined]]);
    expect(flow.edges.find(e => e.to === "end")!.label).toBe("its reply is the answer");
    expect(flow.total).toEqual([{ label: "model calls", value: 3, unit: "count", basis: "measured" },
      { label: "MCP tool calls", value: 5, unit: "count", basis: "measured" },
      { label: "time on the lab’s clock", value: run.totals!.wall_ms, unit: "ms", basis: "measured" }]);
  });

  it("code mode on best-run: the program, then its five tool calls in one box with their times added up, then only what it printed", () => {
    const run = both.code_mode;
    const flow = mcpFlow(run);
    expect(ids(flow)).toEqual(["discover", "call-1", "program-1", "program-1-tools", "call-2", "end", "check"]);
    expect(node(flow, "call-1").stateNote).toBe("Wrote a program");
    const program = run.steps[1] as { wall_ms: number };
    expect(node(flow, "program-1")).toMatchObject({ label: "Program, round 1", kind: "code", state: "done",
      figures: [{ label: "time", value: Math.round(program.wall_ms * 10) / 10, basis: "measured" }] });
    expect(node(flow, "program-1").stateNote).toBeUndefined();
    const tools = node(flow, "program-1-tools");
    const added = run.steps.filter(s => s.kind === "tool").reduce((t, s) => t + exchange(run, (s as { mcp: number }).mcp).ms, 0);
    // Five different calls, not one call run five times: a count in words, not the component's "Ran 5 times".
    expect(tools.rounds).toBeUndefined();
    expect(tools).toMatchObject({ state: "done", stateNote: "5 calls: list_datasets, list_runs, get_run, get_run, get_run",
      figures: [{ label: "time, added up", value: Math.round(added * 10) / 10, basis: "worked_out" }] });
    expect(flow.edges.map(e => [e.from, e.to, e.label])).toContainEqual(["program-1", "program-1-tools", "its tool calls"]);
    expect(flow.edges.map(e => [e.from, e.to, e.label])).toContainEqual(["program-1-tools", "call-2", "only what it printed"]);
    expect(flow.total![0]).toMatchObject({ label: "model calls", value: 2 });
    expect(flow.total![1]).toMatchObject({ label: "MCP tool calls", value: 5 });
  });

  it("refusals: wrong arguments refused by the host before anything was sent; a refused program with no tool calls, then one that ran", () => {
    const loop = mcpFlow(refusals.tool_loop);
    expect(node(loop, "tool-1")).toMatchObject({ state: "failed", stateNote: "Refused: wrong arguments; nothing sent to the server" });
    expect(node(loop, "tool-1").figures).toBeUndefined();
    const code = mcpFlow(refusals.code_mode);
    expect(ids(code)).toEqual(["discover", "call-1", "program-1", "call-2", "program-3", "program-3-tools", "call-3", "end", "check"]);
    expect(node(code, "program-1")).toMatchObject({ state: "failed", stateNote: "Refused before it ran" });
    expect(code.edges.find(e => e.from === "program-1")!.label).toBe("how it ended");
    // The saved runs' other endings.
    expect(node(mcpFlow(runs.code_limit!), "program-1").stateNote).toBe("Stopped at a limit (steps)");
    expect(node(mcpFlow(runs.code_error!), "program-1-tools")).toMatchObject({ state: "failed", stateNote: "1 call; Ran, the MCP server reported an error" });
    expect(node(mcpFlow(runs.code_stopped!), "program-1")).toMatchObject({ state: "stopped", stateNote: "Stop was pressed" });
    const none = mcpFlow(runs.code_no_program!);
    expect(node(none, "program-1")).toMatchObject({ state: "skipped", label: "The host looks for a program in call 1’s reply" });
    expect(node(none, "end")).toMatchObject({ label: "Answered without a program", state: "done" });
  });

  it("no box note repeats its state word", () => {
    for (const run of [...Object.values(runs), ...Object.values(both), ...Object.values(refusals)]) {
      for (const n of mcpFlow(run).nodes) {
        const word = { done: "Done", failed: "Failed", stopped: "Stopped", skipped: "Skipped", running: "Running" }[n.state as string];
        if (word && n.stateNote) expect(n.stateNote.startsWith(word), `${n.id}: ${n.stateNote}`).toBe(false);
      }
    }
  });

  it("left running by a lab that stopped (lab-59e): recorded, the call still out stopped with its outcome not known, then the end", () => {
    for (const { record } of live) {
      const flow = mcpFlow({ ...record, left_running: true });
      expect(flow.mode).toBe("recorded");
      expect(flow.nodes.some(n => n.state === "running"), record.id).toBe(false);
      const out = record.calls.filter(c => c.state === "sent");
      for (const c of out) expect(node(flow, `call-${c.n}`)).toMatchObject({ state: "stopped", stateNote: "Outcome not known: the lab stopped before its reply was saved" });
      expect(flow.nodes.at(-1)).toMatchObject({ id: "end", label: "Left running when the lab stopped", state: "stopped" });
    }
  });

  it("a program left running by a lab that stopped: its outcome is not known, not a failure", () => {
    const run = both.code_mode;
    const i = run.steps.findIndex(s => s.kind === "program" && (s as { source?: string | null }).source != null);
    const steps = run.steps.slice(0, i + 1).map((s, j) => j === i ? { ...s, state: "running" } : s);
    const flow = mcpFlow({ ...run, steps, state: "running", ended: null, ended_detail: null, check: null, totals: undefined, left_running: true } as unknown as McpRecord);
    expect(node(flow, `program-${i}`)).toMatchObject({ state: "stopped", stateNote: "Outcome not known: the lab stopped while it ran" });
  });

  it("live: each read of the batch appends boxes and moves none; a call still out is last, running", () => {
    for (const method of ["tool_loop", "code_mode"] as const) {
      const reads = [...live.filter(r => r.record.pattern === method).map(r => r.record), both[method]];
      let before: Record<string, { layer: number; col: number }> = {};
      let seen: string[] = [];
      for (const [i, read] of reads.entries()) {
        const flow = mcpFlow(read);
        expect(flow.mode).toBe(i < reads.length - 1 ? "live" : "recorded");
        if (i < reads.length - 1) {
          expect(flow.nodes.at(-1)).toMatchObject({ kind: "model", state: "running", stateNote: "Sent; waiting for the reply" });
          expect(flow.nodes.at(-1)!.figures).toBeUndefined();
          expect(flow.source).toMatch(/read again while it runs$/);
        }
        expect(ids(flow).slice(0, seen.length)).toEqual(seen);
        const place = layoutFlow(flow.nodes, flow.edges).place;
        for (const [id, at] of Object.entries(before)) expect(place[id], `${method} read ${i} ${id}`).toEqual(at);
        before = Object.fromEntries(Object.entries(place).map(([id, p]) => [id, { layer: p.layer, col: p.col }]));
        seen = ids(flow);
      }
    }
  });
});

describe("the pair", () => {
  it("finds the run of the other method from the same batch first, else the newest with the same task, model, server, settings and seed", () => {
    expect(partnerOf(both.code_mode, summaries)!.id).toBe(both.tool_loop.id);
    expect(partnerOf(both.tool_loop, summaries)!.id).toBe(both.code_mode.id);
    expect(partnerOf(refusals.tool_loop, summaries)!.id).toBe(refusals.code_mode.id);
    // Another batch's run: the newest of the comparable ones (mcpFixture's best-run code-mode runs, the stopped one too).
    const other = (fixture.summaries as unknown as RunSummary[]);
    const best = partnerOf(runs.loop_best!, other)!;
    expect(best.task_id).toBe("best-run");
    expect(best.id).toBe([runs.code_best!, runs.code_refused!, runs.code_stopped!].sort((a, b) => b.created_at.localeCompare(a.created_at))[0]!.id);
    // Different settings, or the lab's records against the practice ones: no partner.
    expect(partnerOf({ ...both.code_mode, settings: { ...both.code_mode.settings, budget: 12 } }, summaries)).toBeUndefined();
    expect(partnerOf({ ...both.code_mode, settings: { ...both.code_mode.settings, source: "lab" } }, summaries)).toBeUndefined();
    expect(partnerOf(runs.loop_best!, other, { sameBatch: true })).toBeUndefined();
    // While a batch runs, its tool-calls run has no partner yet; its code-mode run has the finished one.
    const codeLive = live.find(r => r.record.pattern === "code_mode")!.record;
    expect(partnerOf(codeLive, summaries, { sameBatch: true })!.id).toBe(both.tool_loop.id);
  });

  it("a partner found by the list is checked on its record: another digest, question, tool list or server version is named, not drawn", () => {
    expect(partnerDiffers(both.code_mode, both.tool_loop)).toEqual([]);
    const pulled = { ...both.tool_loop, model: { ...both.tool_loop.model, digest: "e".repeat(64) } };
    expect(partnerDiffers(both.code_mode, pulled)).toEqual(["the model’s digest"]);
    const asked = { ...both.tool_loop, task: { ...both.tool_loop.task, question: "Another question?" } };
    expect(partnerDiffers(both.code_mode, asked)).toEqual(["the question"]);
    const listed = { ...both.tool_loop, mcp: { ...both.tool_loop.mcp!, tools: both.tool_loop.mcp!.tools.slice(1) } };
    expect(partnerDiffers(both.code_mode, listed)).toEqual(["the tools the server listed"]);
    const version = { ...both.tool_loop, mcp: { ...both.tool_loop.mcp!, server: { ...both.tool_loop.mcp!.server, version: "0.0.0-other" } } };
    expect(partnerDiffers(both.code_mode, version)).toEqual(["the server’s version"]);
  });

  it("two lanes, tool calls first, that share only the listing, so they start on the same row", () => {
    const lanes = mcpPair([both.code_mode, both.tool_loop], methods);
    expect(lanes.map(l => l.title)).toEqual(["Tool calls", "Code mode"]);
    const [a, b] = lanes.map(l => l.record);
    expect(ids(b!)).toEqual(["discover", "b-call-1", "b-program-1", "b-program-1-tools", "b-call-2", "b-end", "b-check"]);
    expect(ids(a!).filter(id => ids(b!).includes(id))).toEqual(["discover"]);
    const prepared = prepare(lanes.map(({ title, record }) => ({ title, record })));
    expect(prepared.ok && prepared.lanes.map(l => l.shift)).toEqual([0, 0]);
    expect(a!.source).toMatch(/^Run .+ \(Tool calls\), seed 1, from its saved record$/);
  });
});
