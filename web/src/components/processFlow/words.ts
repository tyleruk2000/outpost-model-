/**
 * The words the drawing and its table share, so both say the same thing: each state's
 * word and mark, each kind's word, a figure in words, and where a step went next.
 */
import { formatBytes, formatCount, formatNumber, formatPercent } from "../format";
import type { FlowAcross, FlowEdge, FlowLane, FlowNode, FlowRecord, Figure, NodeKind, StepState } from "./types";

/** The word is the meaning; the mark (hidden from screen readers) and the colour add to it. */
export const STATE_WORDS: Record<StepState, { word: string; mark: string }> = {
  not_started: { word: "Not started", mark: "○" },
  running: { word: "Running", mark: "●" },
  done: { word: "Done", mark: "✓" },
  failed: { word: "Failed", mark: "✕" },
  skipped: { word: "Skipped", mark: "–" },
  not_reached: { word: "Not reached", mark: "·" },
  waiting: { word: "Waiting", mark: "⏸" },
  stopped: { word: "Stopped", mark: "■" },
};

export const KIND_WORDS: Record<NodeKind, string> = {
  model: "Model call", code: "Code", check: "Check", tool: "Tool", person: "You", data: "Data", end: "End",
};

export const MODE_WORDS: Record<FlowRecord["mode"], string> = {
  live: "Live: read again while it runs",
  recorded: "Recorded",
  plan: "Nothing has run yet",
  example: "An illustration, not a measurement of your lab",
};

const BASIS_WORDS: Record<Figure["basis"], string> = { measured: "", reported: " (reported)", worked_out: " (worked out)", planned: " (planned)" };

/** A figure's value alone: "812 ms", "42.5%", "not recorded". */
export function figureValue(figure: Figure): string {
  if (figure.text != null) return figure.text;
  const v = figure.value;
  if (v == null) return "not recorded";
  switch (figure.unit) {
    // A measured time that rounds to 0.0 is not "0 ms".
    case "ms": return v > 0 && v < 0.05 ? "under 0.1 ms" : `${formatNumber(v, { digits: 1 })} ms`;
    case "s": return `${formatNumber(v, { digits: 2 })} s`;
    case "bytes": return formatBytes(v);
    case "share": return v > 0 && v < 0.0005 ? "under 0.1%" : formatPercent(v, { digits: 1 });
    case "score": return `${v > 0 ? "+" : v < 0 ? "−" : ""}${formatNumber(Math.abs(v), { digits: 2, minDigits: 2 })}`;
    case "permits": return formatNumber(v, { digits: 2 });
    case "tokens":
    case "count": return formatCount(v);
  }
}

/** A figure in words with its basis: "time: 812 ms", "tokens read: 61 (reported)", "time: not recorded". */
export function figureWords(figure: Figure): string {
  return `${figure.label}: ${figureValue(figure)}${figure.value == null && figure.text == null ? "" : BASIS_WORDS[figure.basis]}`;
}

const sentence = (text: string) => /[.!?:]$/.test(text) ? text : `${text}.`;

/** A box's accessible name: its kind, label, state word, note, figures, words and highlight. */
export function nodeName(node: FlowNode, figuresShown = node.figures ?? []): string {
  const parts = [KIND_WORDS[node.kind], node.label, STATE_WORDS[node.state].word];
  if (node.stateNote) parts.push(node.stateNote);
  if (node.rounds != null) parts.push(roundsWords(node.rounds));
  if (figuresShown.length) parts.push(figuresShown.map(figureWords).join("; "));
  if (node.tags?.length) parts.push(node.tags.join(", "));
  if (node.marks?.length) parts.push(node.marks.join(", "));
  if (node.highlight) parts.push(node.highlight);
  return parts.map(sentence).join(" ");
}

export const roundsWords = (rounds: number) => `Ran ${formatCount(rounds)} ${rounds === 1 ? "time" : "times"}`;

export function edgeNote(edge: FlowEdge): string {
  const bits = [edge.label, edge.figure ? figureWords(edge.figure) : undefined].filter(Boolean);
  return bits.length ? ` (${bits.join(", ")})` : "";
}

/** An edge not yet decided: before a run in a plan, "not yet" while a live run is still going. */
const takenWords = (taken: boolean | null, mode: FlowRecord["mode"]) => taken === null ? (mode === "live" ? "not yet" : "before a run") : taken ? "taken" : "not taken";

/** How a parent's outgoing edges are said, before or after a run. */
export function fanOutWords(parent: FlowNode, record: FlowRecord, labelOf: (id: string) => string): string | null {
  if (!parent.fanOut) return null;
  const out = record.edges.filter(e => e.from === parent.id && !e.back);
  const before = record.mode === "plan" || out.every(e => e.taken === null);
  if (parent.fanOut === "all") return before ? "All of these run" : "All of these ran";
  if (before) return "One of these is chosen";
  const chosen = out.find(e => e.taken);
  return chosen ? `This one was chosen: ${labelOf(chosen.to)}` : "None of these was chosen";
}

/** Where the run went from a box and why: the box's description, and the table's "goes to". */
export function wentOnWords(node: FlowNode, record: FlowRecord, labelOf: (id: string) => string): string {
  if (node.state === "not_reached") return "Not reached.";
  const out = record.edges.filter(e => e.from === node.id && !e.back);
  const back = record.edges.filter(e => e.from === node.id && e.back);
  const parts: string[] = [];
  if (out.length === 1) {
    const edge = out[0]!;
    const verb = edge.taken === null ? "Goes on to" : edge.taken ? "Went on to" : "Did not go on to";
    parts.push(sentence(`${verb}: ${labelOf(edge.to)}${edgeNote(edge)}`));
  } else if (out.length > 1) {
    const how = fanOutWords(node, record, labelOf);
    parts.push(`${how ? `${how}. ` : ""}Next: ${out.map(e => `${labelOf(e.to)}, ${takenWords(e.taken, record.mode)}${edgeNote(e)}`).join("; ")}.`);
  }
  for (const edge of back) {
    const times = edge.times == null ? "" : `, ${formatCount(edge.times)} ${edge.times === 1 ? "time" : "times"}`;
    parts.push(sentence(`${edge.taken === null ? "Goes back to" : edge.taken ? "Went back to" : "Did not go back to"}: ${labelOf(edge.to)}${times}${edgeNote(edge)}`));
  }
  // The run ended at a last box only if it got there and is not still there: a step still running in a live
  // record has nothing after it yet, and one not started (a run waiting for a person) is the last step.
  if (!out.length && !back.length) {
    parts.push(node.after ? sentence(node.after) : record.mode === "live" && (node.state === "running" || node.state === "waiting") ? "Nothing after it yet."
      : record.mode === "plan" || node.state === "not_started" ? "The last step." : "The run ended here.");
  }
  return parts.join(" ");
}

/** Where a box's arrows came from: the table's "comes from". */
export function cameFromWords(node: FlowNode, record: FlowRecord, labelOf: (id: string) => string): string {
  const arriving = record.edges.filter(e => e.to === node.id);
  if (!arriving.length) return "The start";
  return arriving.map(e => `${labelOf(e.from)}${e.back ? ", going back" : ""}, ${takenWords(e.taken, record.mode)}${edgeNote(e)}`).join("; ");
}

/** The arrows between lanes that start ("out") or end ("in") at a box, or both, in words. */
export function acrossWords(lane: number, id: string, lanes: readonly FlowLane[], across: readonly FlowAcross[], which: "out" | "in" | "both" = "both"): string[] {
  const name = (l: number, node: string) => `${lanes[l]?.title ?? `lane ${l + 1}`}, ${lanes[l]?.record.nodes.find(n => n.id === node)?.label ?? node}`;
  return across.flatMap(a => [
    ...(which !== "in" && a.fromLane === lane && a.from === id ? [`${a.label}: to ${name(a.toLane, a.to)}`] : []),
    ...(which !== "out" && a.toLane === lane && a.to === id ? [`${a.label}: from ${name(a.fromLane, a.from)}`] : []),
  ]);
}
