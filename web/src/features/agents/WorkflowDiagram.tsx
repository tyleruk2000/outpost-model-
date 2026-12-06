/**
 * A workflow drawn as its real steps (the stages `server/modellab/agents/workflows.py` records),
 * with one run flowing through it: each box says whether that step ran, was stopped by a gate,
 * was not reached, or is waiting. Plain SVG; every box is a button, and the list under the
 * drawing says the same in words.
 */
import { useId } from "react";
import type { RunRecord, Stage, WorkflowId } from "./api";

export interface DiagramNode { id: string; label: string; col: number; row: number; kind: Stage["kind"] | "check";
  /** The stage ids this box stands for (a loop box stands for every round). */
  stages: (id: string) => boolean }
export interface Diagram { nodes: DiagramNode[]; edges: [string, string][]; loop?: [string, string, string]; cols: number; rows: number }

const node = (id: string, label: string, col: number, row: number, kind: DiagramNode["kind"], match?: (s: string) => boolean): DiagramNode =>
  ({ id, label, col, row, kind, stages: match ?? (s => s === id) });

/** The boxes and arrows of each workflow, as the server's code runs it. */
export function diagramFor(pattern: WorkflowId, votes = 3, routes: [string, string][] = []): Diagram {
  const check = (row: number, col = 0) => node("check", "The code checks the answer", col, row, "check", () => false);
  switch (pattern) {
    case "single":
      return { cols: 1, rows: 3, nodes: [node("facts", "The code reads the facts", 0, 0, "code"), node("answer", "One call answers", 0, 1, "call"), check(2)],
        edges: [["facts", "answer"], ["answer", "check"]] };
    case "chain": {
      const ids: [string, string, DiagramNode["kind"]][] = [["facts", "The code reads the facts", "code"], ["extract", "Call 1: list the numbers", "call"],
        ["gate-1", "Gate 1: numbers in the facts?", "gate"], ["formula", "Call 2: write the arithmetic", "call"],
        ["gate-2", "Gate 2: arithmetic on them? Calculator works it out", "gate"], ["write", "Call 3: write the answer", "call"],
        ["gate-3", "Gate 3: answer keeps the result?", "gate"]];
      const nodes = [...ids.map(([id, label, kind], i) => node(id, label, 0, i, kind)), check(ids.length)];
      return { cols: 1, rows: nodes.length, nodes, edges: nodes.slice(1).map((n, i) => [nodes[i]!.id, n.id]) };
    }
    case "routing": {
      const list = routes.length ? routes : [["garden_counts", "Plants and water"], ["seed_order", "The seed order"], ["rota", "The watering rota"]] as [string, string][];
      const branches = list.map(([key, title], i) => node(`route-${key}`, `Route: ${title}`, i, 1, "call"));
      return { cols: list.length, rows: 3, nodes: [node("classify", "Call 1: choose a route", 1, 0, "call"), ...branches, check(2, 1)],
        edges: [...branches.map(b => ["classify", b.id] as [string, string]), ...branches.map(b => [b.id, "check"] as [string, string])] };
    }
    case "sections": {
      const parts = [1, 2, 3].map(i => node(`section-${i}`, `Section ${i}: facts and one call`, i - 1, 0, "call"));
      return { cols: 3, rows: 3, nodes: [...parts, node("join", "The code joins the answers", 1, 1, "code"), check(2, 1)],
        edges: [...parts.map(p => [p.id, "join"] as [string, string]), ["join", "check"]] };
    }
    case "votes": {
      const many = Array.from({ length: votes }, (_, i) => node(`vote-${i + 1}`, `Vote ${i + 1}`, i, 1, "call"));
      const mid = Math.floor((votes - 1) / 2);
      return { cols: votes, rows: 4, nodes: [node("facts", "The code reads the facts", mid, 0, "code"), ...many,
        node("tally", "The code counts the votes", mid, 2, "code"), check(3, mid)],
        edges: [...many.map(v => ["facts", v.id] as [string, string]), ...many.map(v => [v.id, "tally"] as [string, string]), ["tally", "check"]] };
    }
    case "evaluator":
      return { cols: 1, rows: 4, nodes: [node("facts", "The code reads the facts", 0, 0, "code"),
        node("draft", "Generator writes a draft", 0, 1, "call", s => s.startsWith("draft-")),
        node("review", "Evaluator approves or gives feedback", 0, 2, "call", s => s.startsWith("review-")), check(3)],
        edges: [["facts", "draft"], ["draft", "review"], ["review", "check"]], loop: ["review", "draft", "not approved"] };
    case "durable": {
      const ids: [string, string, DiagramNode["kind"]][] = [["facts", "The code reads the facts", "code"], ["extract", "Call 1: list the numbers", "call"],
        ["gate-1", "Gate 1: numbers in the facts?", "gate"], ["formula", "Call 2: write the arithmetic", "call"],
        ["gate-2", "Gate 2: arithmetic on them? Calculator works it out", "gate"], ["write", "Call 3: write the answer", "call"],
        ["gate-3", "Gate 3: answer keeps the result?", "gate"], ["note", "The code writes the line to the notes", "tool"]];
      const nodes = [...ids.map(([id, label, kind], i) => node(id, label, 0, i, kind)), check(ids.length)];
      return { cols: 1, rows: nodes.length, nodes, edges: nodes.slice(1).map((n, i) => [nodes[i]!.id, n.id]) };
    }
    case "approval": {
      const ids: [string, string, DiagramNode["kind"]][] = [["facts", "The code reads the facts", "code"], ["line", "Call 1: write the line", "call"],
        ["gate", "Gate: one short line?", "gate"], ["approve", "You approve or reject", "approval"], ["write", "The code writes notes.txt", "tool"]];
      const nodes = [...ids.map(([id, label, kind], i) => node(id, label, 0, i, kind)), check(ids.length)];
      return { cols: 1, rows: nodes.length, nodes, edges: nodes.slice(1).map((n, i) => [nodes[i]!.id, n.id]) };
    }
  }
}

export type NodeState = "idle" | "done" | "failed" | "stopped" | "running" | "waiting" | "skipped" | "passed" | "check_failed" | "replayed";

export const STATE_WORD: Record<NodeState, string> = {
  idle: "Not run yet", done: "Done", failed: "Stopped here", stopped: "Stopped", running: "Running", waiting: "Waiting for you",
  skipped: "Not reached", passed: "Passed the check", check_failed: "Failed the check", replayed: "Replayed from the journal",
};

/** What happened at one box in this run. */
export function nodeState(n: DiagramNode, record: RunRecord | undefined): { state: NodeState; stages: Stage[] } {
  if (!record?.workflow) return { state: "idle", stages: [] };
  if (n.kind === "check") return { state: !record.check ? (record.state === "running" || record.state === "waiting" ? "skipped" : "skipped")
    : record.check.passed ? "passed" : "check_failed", stages: [] };
  const stages = record.workflow.stages.filter(s => n.stages(s.id));
  if (!stages.length) return { state: "skipped", stages };
  const last = stages.at(-1)!;
  if (last.state === "running") return { state: n.kind === "approval" && record.state === "waiting" ? "waiting" : "running", stages };
  if (last.state === "done" && last.source === "replayed") return { state: "replayed", stages };
  return { state: last.state, stages };
}

const W = 168, H = 76, GX = 24, GY = 32, PAD = 16, LOOP = 72;

function lines(text: string, max = 24): string[] {
  const out: string[] = [];
  for (const word of text.split(" ")) {
    const last = out.at(-1);
    if (last !== undefined && (last + " " + word).length <= max) out[out.length - 1] = last + " " + word;
    else out.push(word);
  }
  return out.slice(0, 3);
}

export function WorkflowDiagram({ pattern, record, votes, routes, selected, onSelect }: {
  pattern: WorkflowId; record?: RunRecord; votes?: number; routes?: [string, string][];
  selected?: string; onSelect?: (id: string) => void;
}) {
  const arrow = useId();
  const plan = diagramFor(pattern, record?.settings.votes ?? votes, routes);
  const width = PAD * 2 + plan.cols * W + (plan.cols - 1) * GX + (plan.loop ? LOOP : 0);
  const height = PAD * 2 + plan.rows * H + (plan.rows - 1) * GY;
  const at = new Map(plan.nodes.map(n => [n.id, { x: PAD + n.col * (W + GX), y: PAD + n.row * (H + GY) }]));
  const states = new Map(plan.nodes.map(n => [n.id, nodeState(n, record)]));
  const wide = plan.cols > 1;
  return <div className={`ag-diagram${wide ? " ag-diagram--wide" : ""}`} role="region" aria-label={wide ? "Workflow drawing, scrolls sideways on a narrow screen" : "Workflow drawing"}>
    <svg viewBox={`0 0 ${width} ${height}`} role="group" aria-label={`The steps of this workflow${record ? ", with this run's outcome at each step" : ""}`}
      style={{ maxInlineSize: `${width / 16}rem` }}>
      <defs><marker id={arrow} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" className="ag-diagram__head" /></marker></defs>
      {plan.edges.map(([a, b]) => {
        const p = at.get(a)!, q = at.get(b)!;
        const reached = states.get(b)!.state !== "skipped" && states.get(b)!.state !== "idle";
        return <line key={`${a}-${b}`} className={`ag-diagram__edge${reached ? " ag-diagram__edge--taken" : ""}`}
          x1={p.x + W / 2} y1={p.y + H} x2={q.x + W / 2} y2={q.y - 2} markerEnd={`url(#${arrow})`} />;
      })}
      {plan.loop && (() => {
        const [from, to, label] = plan.loop;
        const p = at.get(from)!, q = at.get(to)!, x = p.x + W + LOOP * 0.6;
        return <g><path className="ag-diagram__edge ag-diagram__edge--loop" d={`M ${p.x + W} ${p.y + H / 2} H ${x} V ${q.y + H / 2} H ${q.x + W + 2}`}
          fill="none" markerEnd={`url(#${arrow})`} />
          <text className="ag-diagram__note" x={x + 14} y={(p.y + q.y + H) / 2} transform={`rotate(-90 ${x + 14} ${(p.y + q.y + H) / 2})`} textAnchor="middle">{label}</text></g>;
      })()}
      {plan.nodes.map(n => {
        const { x, y } = at.get(n.id)!;
        const { state, stages } = states.get(n.id)!;
        const rounds = n.id === "draft" || n.id === "review" ? stages.length : 0;
        const altered = stages.some(s => s.altered);
        const word = STATE_WORD[state] + (rounds > 1 ? ` · ${rounds} rounds` : "") + (altered ? " · injected" : "");
        const text = lines(n.label);
        const can = !!onSelect && n.kind !== "check" && stages.length > 0;
        return <g key={n.id} className={`ag-node ag-node--${state} ag-node--${n.kind}`} aria-current={selected === n.id ? "step" : undefined}
          {...(can ? { role: "button", tabIndex: 0, "data-no-explain": "view", "aria-label": `${n.label}: ${word}. Show its details.`,
            onClick: () => onSelect!(n.id), onKeyDown: (event: React.KeyboardEvent) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect!(n.id); } } }
            : { role: "img", "aria-label": `${n.label}: ${word}` })}>
          <rect x={x} y={y} width={W} height={H} rx={4} className="ag-node__box" />
          {text.map((t, i) => <text key={i} className="ag-node__label" x={x + 10} y={y + 17 + i * 14}>{t}</text>)}
          <text className="ag-node__state" x={x + 10} y={y + H - 8}>{word}</text>
        </g>;
      })}
    </svg>
  </div>;
}
