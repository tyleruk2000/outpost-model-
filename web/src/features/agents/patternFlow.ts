/**
 * One agent-pattern run as a process flow (lab-e5i phase 3): the run's own `steps`, in the
 * order the runner (`server/modellab/agents/runner.py`) recorded them, unrolled one box per
 * step (decision 9 of the design): each model call, each tool request with the host's verdict,
 * a reply the host could not read, the plan and its check; then how the run ended and the
 * code's check of the answer. Every box is set by a field of the record; none is written
 * without one.
 *
 * Tools a reply asked for together sit side by side under the call (all of them ran or were
 * refused: the host checks each) and all lead to the next call, which is sent their results.
 * Tools the code calls itself (the fixed workflow) run one after another.
 *
 * Live: the record is read again while the run goes (`useRun`), and the server saves it when a
 * call is sent, so a call still out (state "sent", no step yet) is drawn last, running. Boxes
 * are made in the record's order and keyed by the call's number or the step's place, both of
 * which only grow, so a poll appends boxes and never moves one already drawn.
 *
 * A run whose unrolled flow would pass the component's limit (the call budget allows 12 calls,
 * each of which may ask for several tools) is folded: one model-call box and one tool box with
 * how many times each ran and a loop back, with the sentence "Folded: {n} rounds; each is a
 * row in the list of steps below" (the list under the flow, `Trajectory`, keeps every one).
 *
 * One figure a box, from the record: a model call's time (`wall_ms`, measured by the Ollama
 * client, the time the list of steps shows); a tool's characters sent back to the model (the length of the `content`
 * the host added to the conversation, counted); a plan's steps. A call still out has none.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord } from "../../components/processFlow/types";
import { LIMITS } from "../../components/processFlow/types";
import { shortId } from "../../components/recordNames";
import { type Call, isLeftRunning, isLive, type RunRecord, type Step } from "./api";
import { endWord, LEFT_RUNNING, verdictWord } from "./shared";

/** Where each box came from in the record, for the screen's detail. */
export type PatternBox =
  | { kind: "call"; call: Call; step: number | null }
  | { kind: "tool" | "parse_error" | "plan"; step: number }
  | { kind: "end" | "check" }
  /** A folded run's model calls or tool requests: every one is in the list of steps. */
  | { kind: "folded"; of: "calls" | "tools" };

// The call's own time, as the list of steps shows it: `wall_ms`, measured by the Ollama client around the request.
const time = (call: Call): Figure[] | undefined => call.wall_ms == null ? undefined
  : [{ label: "time", value: Math.round(call.wall_ms * 10) / 10, unit: "ms", basis: "measured" }];

const short = (value: unknown, max = 40) => {
  const text = typeof value === "string" ? value : JSON.stringify(value) ?? "";
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

/** What a call's reply did, in the record's words. */
function callNote(call: Call): string | undefined {
  if (call.state === "sent") return "Sent; waiting for the reply";
  if (call.error) return `Ollama refused: ${call.error}`;
  const asked = call.reply?.tool_calls?.length ?? 0;
  if (asked) return `Asked for ${asked === 1 ? "a tool" : `${asked} tools`}`;
  if (call.done_reason && call.done_reason !== "stop") return `Stopped: ${call.done_reason}`;
  return call.reply?.content?.trim() ? "Wrote text" : "Wrote no text";
}

/** The record's steps as boxes and arrows, unrolled; `boxes` says where each box came from. */
export interface PatternFlowOptions {
  /** Whether the run's list of steps (`Trajectory`) is under the flow, as in "What happened, step by step"; the run going now has none. */
  listBelow?: boolean;
}

export function patternFlow(record: RunRecord, { listBelow = true }: PatternFlowOptions = {}): FlowRecord & { boxes: Record<string, PatternBox>; folded: boolean } {
  const live = isLive(record);
  const left = isLeftRunning(record);
  const calls = new Map(record.calls.map(c => [c.n, c]));
  const nodes: FlowNode[] = [];
  const edges: FlowEdge[] = [];
  const boxes: Record<string, PatternBox> = {};
  // The boxes the next one follows: one, or the tools a reply asked for together.
  let previous: string[] = [];
  let groupOf: number | null = null;
  const follow = (id: string, label?: string) => {
    for (const [i, from] of previous.entries()) edges.push({ from, to: id, taken: true, ...(label && i === 0 ? { label } : {}) });
    previous = [id];
    groupOf = null;
  };

  for (const [i, step] of record.steps.entries()) {
    if (step.kind === "model_call") {
      const call = calls.get(step.call);
      if (!call) continue;
      const id = `call-${call.n}`;
      nodes.push({ id, label: `Call ${call.n}, ${call.role}`, kind: "model", state: call.state === "failed" ? "failed" : "done",
        ...(callNote(call) ? { stateNote: callNote(call) } : {}), ...(time(call) ? { figures: time(call) } : {}) });
      boxes[id] = { kind: "call", call, step: i };
      follow(id, previous.length && previous.every(p => p.startsWith("tool-")) ? "results sent back" : undefined);
      continue;
    }
    const id = `${step.kind === "tool" ? "tool" : step.kind === "plan" ? "plan" : "parse"}-${i}`;
    boxes[id] = { kind: step.kind === "parse_error" ? "parse_error" : step.kind, step: i };
    if (step.kind === "tool") {
      const ran = step.verdict === "ran";
      const fixed = step.call == null;
      nodes.push({ id, label: `${step.tool}(${short(step.arguments)})`, kind: "tool",
        state: ran ? "done" : step.verdict === "needs_approval" ? "stopped" : "failed",
        stateNote: `${verdictWord[step.verdict]}${step.repeat ? "; the same request as before" : ""}${fixed ? "; called by the code" : step.source === "text" ? "; read from the reply’s text" : ""}`,
        figures: [{ label: "characters sent back", value: step.content.length, unit: "count", basis: "measured" }] });
      if (!fixed && groupOf === step.call) {
        // Another tool from the same reply: beside the others, from the same call.
        const call = `call-${step.call}`;
        edges.push({ from: call, to: id, taken: true });
        previous.push(id);
        nodes.find(n => n.id === call)!.fanOut = "all";
      } else {
        follow(id);
        groupOf = fixed ? null : step.call;
      }
      continue;
    }
    if (step.kind === "plan") {
      nodes.push({ id, label: "The code checks the plan", kind: "check", state: step.valid ? "done" : "failed",
        stateNote: step.valid ? "A JSON list of steps" : "Not a JSON list of steps: the run cannot go on",
        ...(step.items ? { figures: [{ label: "steps planned", value: step.items.length, unit: "count", basis: "measured" }] } : {}) });
      follow(id);
      continue;
    }
    nodes.push({ id, label: "The host reads the reply", kind: "check", state: "failed", stateNote: `Unreadable: ${step.error}` });
    follow(id);
  }
  // "All of these ran" only when the host ran every tool of the group; with one refused, the group is side by side and no more.
  for (const n of nodes) {
    if (n.fanOut && edges.some(e => e.from === n.id && nodes.find(t => t.id === e.to)?.state !== "done")) delete n.fanOut;
  }
  // A call still out: sent, no reply and so no step yet. Left out by a lab that stopped, its outcome is not known.
  for (const call of record.calls) {
    if (call.state !== "sent" || boxes[`call-${call.n}`] || !(live || left)) continue;
    const id = `call-${call.n}`;
    nodes.push({ id, label: `Call ${call.n}, ${call.role}`, kind: "model", ...(live ? { state: "running" as const, stateNote: callNote(call) }
      : { state: "stopped" as const, stateNote: LEFT_RUNNING.call }) });
    boxes[id] = { kind: "call", call, step: null };
    follow(id, previous.length && previous.every(p => p.startsWith("tool-")) ? "results sent back" : undefined);
  }

  if (!live && record.ended) {
    const ok = record.ended === "answer";
    nodes.push({ id: "end", label: endWord[record.ended], kind: "end", state: ok ? "done" : record.ended === "stopped" ? "stopped" : "failed",
      ...(record.ended_detail && !ok ? { stateNote: record.ended_detail } : {}) });
    boxes.end = { kind: "end" };
    follow("end", ok && previous.some(p => p.startsWith("call-")) ? "its reply is the answer" : undefined);
  } else if (left) {
    nodes.push({ id: "end", label: LEFT_RUNNING.end, kind: "end", state: "stopped" });
    boxes.end = { kind: "end" };
    follow("end");
  }
  if (record.check) {
    const passed = record.check.passed;
    nodes.push({ id: "check", label: "The code checks the answer", kind: "check",
      state: passed == null ? "skipped" : passed ? "done" : "failed",
      stateNote: passed == null ? "Not checked" : passed ? "Passed the check" : "Failed the check" });
    boxes.check = { kind: "check" };
    follow("check");
  }

  const totals = record.totals;
  const total: Figure[] = totals ? [{ label: "time on the lab’s clock", value: totals.wall_ms, unit: "ms", basis: "measured" },
    { label: "model calls", value: totals.model_calls, unit: "count", basis: "measured" }] : [];
  const source = `Run ${shortId(record.id, "agentRun")} (${record.pattern}), from its saved record${live ? ", read again while it runs" : ""}`;
  const flow = { mode: live ? "live" as const : "recorded" as const, source, nodes, edges, ...(total.length ? { total } : {}), boxes, folded: false };
  return nodes.length > LIMITS.nodes || edges.length > LIMITS.edges ? fold(record, flow, listBelow) : flow;
}

/** Past the limit: one model-call box and one tool box, how many times each ran, and a loop back. */
function fold(record: RunRecord, flow: ReturnType<typeof patternFlow>, listBelow: boolean): ReturnType<typeof patternFlow> {
  const callsMade = record.calls.length;
  const tools = record.steps.filter((s): s is Extract<Step, { kind: "tool" }> => s.kind === "tool");
  const refused = tools.filter(t => t.verdict !== "ran").length;
  const timed = record.calls.filter(c => c.wall_ms != null);
  const nodes: FlowNode[] = [
    { id: "calls", label: "Model calls", kind: "model", state: record.calls.some(c => c.state === "sent") ? (flow.mode === "live" ? "running" : "stopped")
      : record.calls.some(c => c.state === "failed") ? "failed" : "done",
      rounds: callsMade, figures: [{ label: "time, the calls’ times added up", value: Math.round(timed.reduce((t, c) => t + c.wall_ms!, 0) * 10) / 10, unit: "ms", basis: "worked_out" }] },
    { id: "tools", label: "Tool requests", kind: "tool", state: refused ? "failed" : "done", rounds: tools.length,
      stateNote: refused ? `${refused} refused or failed` : "All ran" },
  ];
  const edges: FlowEdge[] = [{ from: "calls", to: "tools", taken: true }, { from: "tools", to: "calls", taken: true, back: true, times: Math.max(0, callsMade - 1), label: "results sent back" }];
  const kept = flow.nodes.filter(n => n.id === "end" || n.id === "check");
  let last = "tools";
  for (const n of kept) { edges.push({ from: last, to: n.id, taken: true }); last = n.id; }
  return { ...flow, nodes: [...nodes, ...kept], edges, folded: true,
    note: `Folded: ${callsMade} rounds${flow.mode === "live" ? " so far" : ""}; each is a row in ${listBelow ? "the list of steps below"
      : "this run’s list of steps, shown under “What happened, step by step” once you choose the run"}`,
    boxes: { calls: { kind: "folded", of: "calls" }, tools: { kind: "folded", of: "tools" }, ...Object.fromEntries(kept.map(n => [n.id, flow.boxes[n.id]!])) } };
}
