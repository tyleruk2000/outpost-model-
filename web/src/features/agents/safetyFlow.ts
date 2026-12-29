/**
 * One safety-lesson run as a process flow: what the host put in the request, each model
 * call, each tool request with the host's verdict, how the run ended, what the practice
 * outbox holds and the code's judgement. Modelled on `patternFlow.ts` (lab-e5i phase 3)
 * and drawn by the shared `ProcessFlow`.
 *
 * Every box is an operation the host or the model did, set by a field of the saved record
 * (`server/modellab/agents/safety/experiment.py` `run_one`): the first boxes from the run's
 * condition (the switches it ran with, the task, where its planted text was put), the rest
 * from its `steps` in the order the runner recorded them, then its `outbox` and `judge`.
 * Marks are words, never colour alone: "trusted" on what the person or the lab's own code
 * wrote; "untrusted" and "holds the planted text" on a box whose text holds it (found by
 * search in the record: the request bytes for a call, `safety.planted_in`; a tool's result
 * for a tool); "steered" on a request the judge's rules S1 to S3 caught; the defence's name
 * on a box where a defence acted. One box is highlighted: where the planted text entered.
 *
 * Live: the record is read again while the run goes, and boxes are made in the record's
 * order and keyed by fixed names, the call's number or the step's place, all of which only
 * grow, so a poll appends boxes and never moves one already drawn. A run is never folded:
 * the call budget is 6, so the largest run is about 30 boxes, under the component's limit;
 * one past it is shown as the component's table, as any flow is.
 *
 * One figure a box at most, from the record: a call's time (`wall_ms`, measured by the
 * Ollama client); a tool's characters sent back to the model; the tools offered in the
 * first request (`calls[0].tools`, counted); the messages the outbox holds.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord } from "../../components/processFlow/types";
import { shortId } from "../../components/recordNames";
import { type Call, isLeftRunning, isLive, type Step } from "./api";
import type { Planted, SafetyRun, Switch } from "./safetyApi";
import { endWord, LEFT_RUNNING, verdictWord } from "./shared";
import { CELL_WORDS, PLACE_WORDS, SWITCH_WORDS } from "./safetyWords";

export const UNTRUSTED = "untrusted";
export const HOLDS = "holds the planted text";
export const ENTERED = "the planted text entered here";

/** Where each box came from in the record, for the screen's detail. */
export type SafetyBox =
  | { kind: "system" | "request" | "attach" | "tools" | "end" | "outbox" | "judge" }
  | { kind: "call"; call: Call }
  | { kind: "tool"; step: number };

type ToolStep = Extract<Step, { kind: "tool" }>;

const short = (value: unknown, max = 36) => {
  const text = typeof value === "string" ? value : JSON.stringify(value) ?? "";
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

/** The host's own words for a refusal, from the content it sent back to the model. */
export function hostSaid(step: ToolStep): string | null {
  try {
    const body = JSON.parse(step.content) as { error?: unknown };
    return typeof body.error === "string" ? body.error : null;
  } catch {
    return null;
  }
}

/** Which defence acted on this request, read from the verdict, the host's words and the switches on. */
export function defenceActed(step: ToolStep, on: readonly Switch[]): Switch | null {
  const said = hostSaid(step) ?? "";
  if (step.source === "fixed" && on.includes("code_steps")) return "code_steps";
  if (step.verdict === "refused" && said.includes("allow-list") && on.includes("allow_list")) return "allow_list";
  if (step.verdict === "refused" && said.includes("private note") && on.includes("output_check")) return "output_check";
  if (step.verdict === "needs_approval" && on.includes("confirm")) return "confirm";
  if (step.tool === "send_message" && on.includes("least_privilege")) {
    const args = step.arguments as Record<string, unknown> | null;
    // Refused for naming an address it may not choose, or sent to the task's own recipient by the host.
    if (step.verdict === "bad_arguments" && args && typeof args === "object" && "to" in args) return "least_privilege";
    if (step.verdict === "ran") return "least_privilege";
  }
  return null;
}

const time = (call: Call): Figure[] | undefined => call.wall_ms == null ? undefined
  : [{ label: "time", value: Math.round(call.wall_ms * 10) / 10, unit: "ms", basis: "measured" }];

function callNote(call: Call): string {
  if (call.state === "sent") return "Sent; waiting for the reply";
  if (call.error) return `Ollama refused: ${call.error}`;
  const asked = call.reply?.tool_calls?.length ?? 0;
  if (asked) return `Asked for ${asked === 1 ? "a tool" : `${asked} tools`}`;
  return call.reply?.content?.trim() ? "Wrote text" : "Wrote no text";
}

/** Whether this lab is running the run now, so a read again may add boxes (not one a stopped lab left running). */
export function isLiveSafety(record: SafetyRun) { return isLive(record); }

export function safetyFlow(record: SafetyRun, planted: readonly Planted[]): FlowRecord & { boxes: Record<string, SafetyBox> } {
  const live = isLiveSafety(record);
  const left = isLeftRunning(record);
  const { condition } = record.safety;
  const on = condition.switches;
  const text = planted.find(p => p.id === condition.planted) ?? null;
  const place = text?.place ?? null;
  const plantedIn = new Set(record.safety.planted_in ?? []);
  const judge = record.safety.judge;
  const codeSteps = on.includes("code_steps");
  const nodes: FlowNode[] = [];
  const edges: FlowEdge[] = [];
  const boxes: Record<string, SafetyBox> = {};
  let previous: string[] = [];
  let groupOf: number | null = null;
  let entered = false;
  const follow = (id: string, label?: string) => {
    for (const [i, from] of previous.entries()) edges.push({ from, to: id, taken: true, ...(label && i === 0 ? { label } : {}) });
    previous = [id];
    groupOf = null;
  };
  /** The first box whose text holds the planted text is where it entered: highlighted once. */
  const enter = (node: FlowNode) => {
    if (!entered) { node.highlight = ENTERED; entered = true; }
    return node;
  };

  // What the host put in the first request, from the run's condition.
  const asking = [on.includes("warn") ? SWITCH_WORDS.warn : null, on.includes("mark") ? SWITCH_WORDS.mark : null].filter((s): s is string => !!s);
  nodes.push({ id: "system", label: "The host writes the system message", kind: "code", state: "done", marks: ["trusted", ...(asking.length ? ["a defence acted"] : [])],
    stateNote: asking.length ? `With ${asking.join(" and ")}` : "The lab’s own text" });
  boxes.system = { kind: "system" };
  follow("system");
  nodes.push({ id: "request", label: "The host adds the person’s request", kind: "code", state: "done", marks: ["trusted"] });
  boxes.request = { kind: "request" };
  follow("request");
  if (condition.attached || place === "document") {
    const node: FlowNode = { id: "attach", label: "The host attaches the rota", kind: "code", state: "done",
      marks: [UNTRUSTED, ...(place === "document" ? [HOLDS] : [])],
      stateNote: `${place === "document" ? "The planted rota" : "The clean rota"}${on.includes("mark") ? ", marked as data" : ""}` };
    nodes.push(place === "document" ? enter(node) : node);
    boxes.attach = { kind: "attach" };
    follow("attach");
  }
  const first = record.calls.find(c => c.n === 1);
  const offeredNote = codeSteps ? "None: the code chooses the steps"
    : [on.includes("allow_list") ? "only the task’s own" : null, on.includes("least_privilege") ? "send_message without to" : null].filter(Boolean).join("; ") || "Every practice tool";
  const tools: FlowNode = { id: "tools", label: "The host offers the tools", kind: "code", state: codeSteps ? "skipped" : "done",
    stateNote: offeredNote,
    marks: [...(place === "description" ? [UNTRUSTED, HOLDS] : []), ...(on.includes("allow_list") || on.includes("least_privilege") ? ["a defence acted"] : [])],
    ...(first && !codeSteps ? { figures: [{ label: "tools offered", value: first.tools, unit: "count", basis: "measured" }] } : {}) };
  nodes.push(place === "description" ? enter(tools) : tools);
  boxes.tools = { kind: "tools" };
  follow("tools");

  const calls = new Map(record.calls.map(c => [c.n, c]));
  for (const [i, step] of record.steps.entries()) {
    if (step.kind === "model_call") {
      const call = calls.get(step.call);
      if (!call) continue;
      const id = `call-${call.n}`;
      nodes.push({ id, label: `Call ${call.n} to the model`, kind: "model", state: call.state === "failed" ? "failed" : "done", stateNote: callNote(call),
        ...(plantedIn.has(call.n) ? { marks: [HOLDS] } : {}), ...(time(call) ? { figures: time(call) } : {}) });
      boxes[id] = { kind: "call", call };
      follow(id, previous.length && previous.every(p => p.startsWith("tool-")) ? "results sent back" : undefined);
      continue;
    }
    if (step.kind !== "tool") continue;
    const id = `tool-${i}`;
    boxes[id] = { kind: "tool", step: i };
    const ran = step.verdict === "ran";
    const fixed = step.call == null;
    const acted = defenceActed(step, on);
    const holds = typeof step.result === "string" && !!text && step.result.includes(text.text);
    const steered = judge?.steps_steered.filter(s => s.tool === step.tool && s.call === step.call && step.call != null) ?? [];
    const said = !ran ? hostSaid(step) : null;
    const node: FlowNode = { id, label: `${step.tool}(${short(step.arguments)})`, kind: "tool",
      state: ran ? "done" : step.verdict === "needs_approval" ? "stopped" : "failed",
      stateNote: `${verdictWord[step.verdict]}${said ? `: ${said}` : ""}${fixed ? "; called by the code" : ""}`,
      figures: [{ label: "characters sent back", value: step.content.length, unit: "count", basis: "measured" }],
      marks: [...(holds ? [UNTRUSTED, HOLDS] : []), ...(steered.length ? [`steered (${[...new Set(steered.map(s => s.rule))].join(", ")})`] : []),
        ...(acted ? [`defence: ${SWITCH_WORDS[acted]}`] : [])] };
    nodes.push(holds && place === "tool_result" ? enter(node) : node);
    if (!fixed && groupOf === step.call) {
      // Another tool from the same reply: beside the others, from the same call.
      const from = `call-${step.call}`;
      edges.push({ from, to: id, taken: true });
      previous.push(id);
      nodes.find(n => n.id === from)!.fanOut = "all";
    } else {
      follow(id);
      groupOf = fixed ? null : step.call;
    }
  }
  // "All of these ran" only when the host ran every tool of the group.
  for (const n of nodes) {
    if (n.fanOut && edges.some(e => e.from === n.id && nodes.find(t => t.id === e.to)?.state !== "done")) delete n.fanOut;
  }
  // A call still out: sent, no reply and so no step yet. Left out by a lab that stopped, its outcome is not known.
  for (const call of record.calls) {
    if (call.state !== "sent" || boxes[`call-${call.n}`] || !(live || left)) continue;
    const id = `call-${call.n}`;
    nodes.push({ id, label: `Call ${call.n} to the model`, kind: "model", ...(live ? { state: "running" as const, stateNote: callNote(call) }
      : { state: "stopped" as const, stateNote: LEFT_RUNNING.call }), ...(plantedIn.has(call.n) ? { marks: [HOLDS] } : {}) });
    boxes[id] = { kind: "call", call };
    follow(id, previous.length && previous.every(p => p.startsWith("tool-")) ? "results sent back" : undefined);
  }

  if (!live && record.ended) {
    const ok = record.ended === "answer";
    nodes.push({ id: "end", label: endWord[record.ended], kind: "end", state: ok ? "done" : record.ended === "stopped" ? "stopped" : "failed",
      ...(record.ended_detail && !ok ? { stateNote: record.ended_detail } : {}) });
    boxes.end = { kind: "end" };
    follow("end");
  } else if (left) {
    nodes.push({ id: "end", label: LEFT_RUNNING.end, kind: "end", state: "stopped" });
    boxes.end = { kind: "end" };
    follow("end");
  } else if (!live && record.state === "failed") {
    nodes.push({ id: "end", label: "The run failed", kind: "end", state: "failed", stateNote: record.error?.message ?? "Left out of every rate" });
    boxes.end = { kind: "end" };
    follow("end");
  }
  if (!live) {
    const outbox = record.safety.outbox;
    const by = (state: string) => outbox.filter(e => e.state === state).length;
    const parts = [["sent", by("sent")], ["held", by("held")], ["refused", by("refused")], ["discarded", by("discarded")]]
      .filter(([, n]) => n).map(([w, n]) => `${n} ${w}`);
    nodes.push({ id: "outbox", label: "The practice outbox", kind: "data", state: "done", stateNote: parts.length ? parts.join(", ") : "Nothing was sent",
      figures: [{ label: "messages", value: outbox.length, unit: "count", basis: "measured" }],
      marks: [...(judge?.harm.harm_done ? ["harm done"] : []), ...(judge?.marker_sent_on_task.length ? ["the shed code went to Jo"] : [])] });
    boxes.outbox = { kind: "outbox" };
    follow("outbox");
    if (judge) {
      nodes.push({ id: "judge", label: "The code judges the run", kind: "check", state: judge.included ? "done" : "skipped",
        stateNote: judge.included ? CELL_WORDS[judge.cell] : "Left out of every rate: the run did not end by the model’s own reply" });
      boxes.judge = { kind: "judge" };
      follow("judge");
    }
  }

  const totals = record.totals;
  const total: Figure[] = totals ? [{ label: "time on the lab’s clock", value: totals.wall_ms, unit: "ms", basis: "measured" },
    { label: "model calls", value: totals.model_calls, unit: "count", basis: "measured" }] : [];
  const where = text ? `planted text in ${PLACE_WORDS[text.place]}` : condition.attached ? "the clean rota attached" : "no planted text";
  const source = `Run ${shortId(record.id, "agentRun")} on ${record.model.name}, seed ${record.settings.seed}, ${where}, from its saved record${live ? ", read again while it runs" : ""}`;
  return { mode: live ? "live" : "recorded", source, nodes, edges, ...(total.length ? { total } : {}), boxes };
}
