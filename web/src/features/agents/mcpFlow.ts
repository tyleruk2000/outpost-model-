/**
 * One MCP run as a process flow, and the same task by the other method beside it (lab-e5i
 * phase 4): the run's own `steps` and MCP `exchanges`, in the order `mcp_runs.execute` and
 * `code_mode/pattern.py` recorded them. Every box is set by a field of the record:
 *
 * - "List the server's tools": the run's `tools/list` exchange (its time, measured by the lab).
 * - Each model call (`calls[]`, its `wall_ms`, measured by the Ollama client).
 * - Tool calls: each tool request a reply asked for, with the host's verdict and its
 *   `tools/call` exchange's time; requests from one reply sit side by side under the call and
 *   all lead to the next call, which is sent their results (as the Patterns tab draws them).
 * - Code mode: each program round (its state, its time on the lab's clock), then the tool calls
 *   the program made, in one box with how many there were (`rounds`) and their exchanges' times
 *   added up: they went to the program, not to the model, which is the point of code mode.
 *   A reply the host found no program in is the program box, skipped.
 * - The end (`ended`) and the code's check (`check`).
 *
 * Live: the record is read again while the run goes (`useRun`), and the server saves it when a
 * call is sent, so a call still out is drawn last, running. Box ids are the call's number or
 * the step's place in `steps`, which only grow, so a poll appends boxes and moves none.
 *
 * A pair: two runs of the same task, model, server, settings and seed, one by each method
 * (`partnerOf`), drawn as two lanes, tool calls first. Only the first box ("discover") shares
 * an id, so the two lanes start on the same row and the one with fewer round trips ends sooner.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord, NodeKind } from "../../components/processFlow/types";
import { shortId } from "../../components/recordNames";
import { type Call, isLeftRunning, isLive, type RunSummary } from "./api";
import { isProgram, isTool, type McpMethod, type McpRecord, type McpToolStep, type ProgramState, type ProgramStep } from "./mcpApi";
import { LIMIT_WORDS, programWord } from "./mcpWords";
import { endWord, LEFT_RUNNING, verdictWord } from "./shared";

/** Where each box came from in the record, for the screen's detail. */
export type McpBox =
  | { kind: "discover" }
  | { kind: "call"; call: Call; step: number | null }
  | { kind: "tool" | "program"; step: number }
  /** The tool calls one program made: the steps' places in `record.steps`. */
  | { kind: "program_tools"; program: number; steps: number[] }
  | { kind: "end" | "check" };

export type McpFlow = FlowRecord & { boxes: Record<string, McpBox> };

const round1 = (n: number) => Math.round(n * 10) / 10;
const time = (ms: number | null | undefined, label = "time"): Figure[] | undefined =>
  ms == null ? undefined : [{ label, value: round1(ms), unit: "ms", basis: "measured" }];

const short = (value: unknown, max = 40) => {
  const text = typeof value === "string" ? value : JSON.stringify(value) ?? "";
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

/** What a call's reply did, in the record's words. */
function callNote(call: Call, wroteProgram: boolean): string {
  if (call.state === "sent") return "Sent; waiting for the reply";
  if (call.error) return `Ollama refused: ${call.error}`;
  const asked = call.reply?.tool_calls?.length ?? 0;
  if (asked) return `Asked for ${asked === 1 ? "a tool" : `${asked} tools`}`;
  if (call.done_reason && call.done_reason !== "stop") return `Stopped: ${call.done_reason}`;
  if (wroteProgram) return "Wrote a program";
  return call.reply?.content?.trim() ? "Wrote text" : "Wrote no text";
}

/** A program's state as a box's state, and the record's words for it when they say more than the state word. */
function programState(step: ProgramStep, live: boolean, left: boolean): { state: FlowNode["state"]; note?: string } {
  const s: ProgramState = step.state;
  if (s === "running") return live ? { state: "running", note: "In the lab’s interpreter" } : left ? { state: "stopped", note: LEFT_RUNNING.step }
    : { state: "failed", note: "Did not finish: the run failed while it ran" };
  if (s === "done") return { state: "done" };
  if (s === "stopped") return { state: "stopped", note: "Stop was pressed" };
  if (s === "no_program") return { state: "skipped", note: "No program in the reply; the interpreter ran nothing" };
  if (s === "limit") return { state: "failed", note: `${programWord.limit}${step.limit ? ` (${LIMIT_WORDS[step.limit] ?? step.limit})` : ""}` };
  // "Failed while running" would repeat the box's state word.
  return { state: "failed", note: s === "error" ? "An error ended it while it ran" : programWord[s] };
}

function toolState(step: McpToolStep): FlowNode["state"] {
  return step.verdict === "ran" ? "done" : step.verdict === "needs_approval" ? "stopped" : "failed";
}

export interface McpFlowOptions {
  /** Put before every id but "discover", so a second lane shares only its first box with the first lane. */
  prefix?: string;
  /** The method's title, for the source line: "Tool calls", "Code mode". */
  method?: string;
}

export function mcpFlow(record: McpRecord, { prefix = "", method }: McpFlowOptions = {}): McpFlow {
  const live = isLive(record);
  const left = isLeftRunning(record);
  const calls = new Map(record.calls.map(c => [c.n, c]));
  const exchanges = new Map((record.mcp?.exchanges ?? []).map(e => [e.n, e]));
  const nodes: FlowNode[] = [];
  const edges: FlowEdge[] = [];
  const boxes: Record<string, McpBox> = {};
  const add = (key: string, node: Omit<FlowNode, "id">, box: McpBox) => {
    const id = key === "discover" ? key : `${prefix}${key}`;
    nodes.push({ id, ...node });
    boxes[id] = box;
    return id;
  };
  // The boxes the next one follows: one, or the tools a reply asked for together.
  let previous: string[] = [];
  let label: string | undefined;
  let groupOf: number | null = null;
  const follow = (id: string) => {
    for (const [i, from] of previous.entries()) edges.push({ from, to: id, taken: true, ...(label && i === 0 ? { label } : {}) });
    previous = [id];
    label = undefined;
    groupOf = null;
  };

  const listing = record.mcp?.exchanges.find(e => e.method === "tools/list");
  if (listing) {
    const failed = listing.error != null || listing.status !== 200;
    const listed = record.mcp?.tools.length ?? 0;
    add("discover", { label: "List the server’s tools", kind: "tool", state: failed ? "failed" : "done",
      stateNote: failed ? listing.error?.message ?? `Status ${listing.status}` : `tools/list: ${listed === 1 ? "1 tool" : `${listed} tools`} listed`,
      ...(time(listing.ms) ? { figures: time(listing.ms) } : {}) }, { kind: "discover" });
    previous = ["discover"];
  }

  const programCalls = new Set(record.steps.filter(isProgram).filter(p => p.source != null).map(p => p.call));
  for (const [i, step] of record.steps.entries()) {
    if (step.kind === "model_call") {
      const call = calls.get(step.call);
      if (!call) continue;
      follow(add(`call-${call.n}`, { label: `Call ${call.n}`, kind: "model", state: call.state === "failed" ? "failed" : "done",
        stateNote: callNote(call, programCalls.has(call.n)), ...(time(call.wall_ms) ? { figures: time(call.wall_ms) } : {}) },
      { kind: "call", call, step: i }));
      continue;
    }
    if (isProgram(step)) {
      const { state, note } = programState(step, live, left);
      const id = add(`program-${i}`, { label: step.source == null ? `The host looks for a program in call ${step.call}’s reply` : `Program, round ${step.round}`,
        kind: "code", state, ...(note ? { stateNote: note } : {}),
        ...(step.source != null && time(step.wall_ms) ? { figures: time(step.wall_ms) } : {}) },
      { kind: "program", step: i });
      follow(id);
      // The tool calls this program made, in the order it made them: one box, as they went to the program.
      const made = record.steps.map((s, j) => [s, j] as const)
        .filter(([s]) => isTool(s) && s.source === "program" && s.round === step.round && step.round != null) as [McpToolStep, number][];
      if (made.length) {
        const failed = made.filter(([s]) => s.verdict !== "ran");
        const timed = made.map(([s]) => s.mcp != null ? exchanges.get(s.mcp)?.ms : undefined).filter((ms): ms is number => ms != null);
        label = "its tool calls";
        follow(add(`program-${i}-tools`, { label: "The program’s tool calls", kind: "tool", state: failed.length ? "failed" : "done",
          // A count in words: "Ran 5 times" (the component's `rounds`) would say one call ran five times.
          stateNote: `${made.length === 1 ? "1 call" : `${made.length} calls`}${failed.length
            ? `; ${verdictWord[failed[0]![0].verdict]}${failed.length > 1 ? `, and ${failed.length - 1} more` : ""}`
            : `: ${made.map(([s]) => s.tool).join(", ")}`}`,
          ...(timed.length ? { figures: [{ label: "time, added up", value: round1(timed.reduce((a, b) => a + b, 0)), unit: "ms", basis: "worked_out" }] } : {}) },
        { kind: "program_tools", program: i, steps: made.map(([, j]) => j) }));
      }
      if (step.source != null) label = step.state === "done" ? "only what it printed" : step.state === "running" ? undefined : "how it ended";
      continue;
    }
    if (isTool(step)) {
      if (step.source === "program") continue;
      const id = `${prefix}tool-${i}`;
      const exchange = step.mcp != null ? exchanges.get(step.mcp) : undefined;
      const node: FlowNode = { id, label: `${step.tool}(${short(step.arguments)})`, kind: "tool", state: toolState(step),
        stateNote: `${verdictWord[step.verdict]}${step.repeat ? "; the same request as before" : ""}${step.mcp == null ? "; nothing sent to the server" : ""}`,
        ...(time(exchange?.ms) ? { figures: time(exchange!.ms) } : {}) };
      boxes[id] = { kind: "tool", step: i };
      if (step.call != null && groupOf === step.call) {
        // Another tool from the same reply: beside the others, from the same call.
        const from = `${prefix}call-${step.call}`;
        edges.push({ from, to: id, taken: true });
        nodes.push(node);
        previous.push(id);
        nodes.find(n => n.id === from)!.fanOut = "all";
      } else {
        nodes.push(node);
        follow(id);
        groupOf = step.call;
      }
      label = "results sent back";
      continue;
    }
    if (step.kind === "parse_error") {
      follow(add(`parse-${i}`, { label: "The host reads the reply", kind: "check", state: "failed", stateNote: `Unreadable: ${step.error}` },
        { kind: "tool", step: i }));
    }
  }
  // "All of these ran" only when the host ran every tool of the group.
  for (const n of nodes) {
    if (n.fanOut && edges.some(e => e.from === n.id && nodes.find(t => t.id === e.to)?.state !== "done")) delete n.fanOut;
  }
  // A call still out: sent, no reply and so no step yet. Left out by a lab that stopped, its outcome is not known.
  for (const call of record.calls) {
    if (!(live || left) || call.state !== "sent" || boxes[`${prefix}call-${call.n}`]) continue;
    follow(add(`call-${call.n}`, { label: `Call ${call.n}`, kind: "model", ...(live ? { state: "running" as const, stateNote: callNote(call, false) }
      : { state: "stopped" as const, stateNote: LEFT_RUNNING.call }) }, { kind: "call", call, step: null }));
  }

  if (!live && record.ended) {
    const ok = record.ended === "answer" || record.ended === "no_program";
    if (ok && previous.some(p => p.startsWith(`${prefix}call-`))) label = "its reply is the answer";
    follow(add("end", { label: endWord[record.ended], kind: "end" as NodeKind,
      state: ok ? "done" : record.ended === "stopped" ? "stopped" : "failed",
      ...(record.ended_detail && record.ended !== "answer" ? { stateNote: record.ended_detail } : {}) }, { kind: "end" }));
  } else if (left) {
    follow(add("end", { label: LEFT_RUNNING.end, kind: "end", state: "stopped" }, { kind: "end" }));
  } else if (!live && record.state === "failed") {
    follow(add("end", { label: "The run failed in the lab’s code", kind: "end", state: "failed",
      ...(record.error?.message ? { stateNote: record.error.message } : {}) }, { kind: "end" }));
  }
  if (record.check) {
    const passed = record.check.passed;
    follow(add("check", { label: "The code checks the answer", kind: "check", state: passed == null ? "skipped" : passed ? "done" : "failed",
      stateNote: passed == null ? "Not checked" : passed ? "Passed the check" : `Did not pass${record.check.reasons?.[0] ? `: ${short(record.check.reasons[0], 80)}` : ""}` },
    { kind: "check" }));
  }

  const t = record.totals;
  const total: Figure[] = t ? [{ label: "model calls", value: t.model_calls, unit: "count", basis: "measured" },
    { label: "MCP tool calls", value: t.mcp_calls ?? 0, unit: "count", basis: "measured" },
    { label: "time on the lab’s clock", value: t.wall_ms, unit: "ms", basis: "measured" }] : [];
  const source = `Run ${shortId(record.id, "agentRun")} (${method ?? record.pattern}), seed ${record.settings.seed}, from its saved record${live ? ", read again while it runs" : ""}`;
  return { mode: live ? "live" : "recorded", source, nodes, edges, ...(total.length ? { total } : {}), boxes };
}

const methodOf = (run: RunSummary) => ((run as RunSummary & { method?: McpMethod }).method ?? run.pattern) as McpMethod;
const sourceOf = (run: RunSummary) => (run as RunSummary & { source?: string }).source ?? (run.settings as { source?: string }).source ?? "practice";
const sameSettings = (a: object, b: object) => {
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])].sort();
  return keys.every(k => JSON.stringify((a as Record<string, unknown>)[k]) === JSON.stringify((b as Record<string, unknown>)[k]));
};

/**
 * The saved run of the same task by the other method that can be put beside this one: the same
 * task, model, server, settings and seed (as the comparison groups runs, plus the seed), not
 * running. One from the same batch first (a batch of both methods runs each seed by both), else
 * the newest. What the list does not hold is checked on the record it opens (`partnerDiffers`).
 */
export function partnerOf(record: McpRecord, runs: readonly RunSummary[], { sameBatch = false } = {}): RunSummary | undefined {
  const candidates = runs.filter(r => r.kind === "mcp" && r.id !== record.id && r.state !== "running" && methodOf(r) !== record.pattern
    && r.task_id === record.task.id && r.model === record.model.name && sourceOf(r) === (record.settings.source ?? "practice")
    && sameSettings(r.settings, record.settings));
  const batch = candidates.filter(r => r.group === record.group);
  if (sameBatch) return batch[0];
  return batch[0] ?? [...candidates].sort((a, b) => b.created_at.localeCompare(a.created_at))[0];
}

/**
 * What the list of runs cannot show and the two records must agree on before they are drawn
 * together: the model's digest (a re-pull under the same name is another model), the task's
 * question, the tools the server listed and the server's version. Empty when they agree.
 */
export function partnerDiffers(record: McpRecord, other: McpRecord): string[] {
  const words: string[] = [];
  if (other.model.digest !== record.model.digest) words.push("the model’s digest");
  const question = (r: McpRecord) => (r.task as { question?: string }).question ?? null;
  if (question(other) !== question(record)) words.push("the question");
  const tools = (r: McpRecord) => JSON.stringify([...(r.mcp?.tools ?? [])].sort());
  if (tools(other) !== tools(record)) words.push("the tools the server listed");
  if ((other.mcp?.server?.version ?? null) !== (record.mcp?.server?.version ?? null)) words.push("the server’s version");
  return words;
}

/** Two lanes, tool calls first; only "discover" is shared, so they start on the same row. */
export function mcpPair(records: McpRecord[], methods: Record<McpMethod, { title: string }>): { title: string; record: McpFlow; run: McpRecord }[] {
  const ordered = [...records].sort((a, b) => (a.pattern === "tool_loop" ? 0 : 1) - (b.pattern === "tool_loop" ? 0 : 1));
  return ordered.map((run, i) => {
    const method = methods[run.pattern]?.title ?? run.pattern;
    return { title: method, record: mcpFlow(run, { prefix: i === 0 ? "" : "b-", method }), run };
  });
}
