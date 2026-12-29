/**
 * One agent-pattern run as a process flow (lab-e5i phase 3), drawn by `patternFlow` from the
 * saved record. The detail of a box says what the record holds for that step and, under the
 * list of steps (`Trajectory`), links to the step's row there: the list stays the full account.
 * Read again while the run goes (`useRun` polls while the record says running), the flow
 * appends boxes and moves none, and the selected box stays selected.
 */
import { useEffect, useMemo, useState } from "react";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import { isLeftRunning, type RunRecord, type Step } from "./api";
import { patternFlow, type PatternBox } from "./patternFlow";
import { count, LEFT_RUNNING } from "./shared";
import { stepRowId } from "./Trajectory";

const json = (value: unknown) => typeof value === "string" ? value : JSON.stringify(value);

function BoxDetail({ box, record, onInspect, inList }: { box: PatternBox | undefined; record: RunRecord; onInspect?: (n: number) => void; inList: boolean }) {
  if (!box) return null;
  const row = box.kind === "call" || box.kind === "tool" || box.kind === "plan" || box.kind === "parse_error" ? box.step
    : box.kind === "folded" ? null : "end";
  // Focus scrolls the row into view and puts the keyboard there.
  const go = (id: string) => document.getElementById(id)?.focus();
  const link = inList && row != null
    ? <p className="ag-note"><button type="button" className="button button--small" data-no-explain="view" onClick={() => go(stepRowId(record.id, row))}>Show this step in the list</button></p> : null;
  if (box.kind === "call") {
    const { call } = box;
    return <>
      <p className="ag-note">{call.state === "sent" && isLeftRunning(record) ? "The lab stopped before its reply was saved, so whether Ollama answered it is not known."
        : call.state === "sent" ? "Its reply has not come back yet; the record holds its counts once it does."
        : `Read ${count(call.usage?.prompt_eval_count)} tokens, wrote ${count(call.usage?.eval_count)} (Ollama’s counts).`}</p>
      {call.reply?.content?.trim() && <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Reply text of call ${call.n}`}>{call.reply.content.trim().slice(0, 600)}</pre>}
      {call.state !== "sent" && onInspect && <p className="ag-note"><button type="button" className="button button--small" data-no-explain="view"
        aria-label={`Inspect the context of call ${call.n}`} onClick={() => onInspect(call.n)}>Inspect context</button></p>}
      {link}
    </>;
  }
  if (box.kind === "tool") {
    const step = record.steps[box.step] as Extract<Step, { kind: "tool" }>;
    return <>
      <p className="ag-note">Arguments: <code className="ag-wrap">{json(step.arguments)}</code></p>
      <p className="ag-note">Sent back to the model: <code className="ag-wrap">{step.content}</code></p>
      {link}
    </>;
  }
  if (box.kind === "plan") {
    const step = record.steps[box.step] as Extract<Step, { kind: "plan" }>;
    return <>{step.items && <ol className="ag-list">{step.items.map((item, j) => <li key={j}>{item}</li>)}</ol>}{link}</>;
  }
  if (box.kind === "parse_error") return <><p className="ag-note">The host sent the model a note saying so, and the loop went on.</p>{link}</>;
  if (box.kind === "folded") return <p className="ag-note">{inList ? "Every one of these is a row in the list of steps below."
    : "Every one of these is a row in this run’s list of steps, shown under “What happened, step by step” once you choose the run."}</p>;
  if (box.kind === "check" && record.check) return <><p className="ag-note">{record.check.rule}{record.check.reasons?.length ? ` ${record.check.reasons.join(" ")}` : ""}</p>{link}</>;
  if (isLeftRunning(record)) return <><p className="ag-note">{LEFT_RUNNING.page}</p>{link}</>;
  return <>{record.answer != null && <p className="ag-note"><strong>Final answer:</strong> {record.answer || "(empty)"}</p>}{link}</>;
}

/** The box to open first: the call still out, else the first that failed, else none. */
function first(nodes: FlowNode[]) {
  return nodes.find(n => n.state === "running")?.id ?? nodes.find(n => n.state === "failed")?.id ?? null;
}

export function PatternRunFlow({ record, label, onInspect, inList = false }: { record: RunRecord; label: string; onInspect?: (n: number) => void; inList?: boolean }) {
  const flow = useMemo(() => patternFlow(record, { listBelow: inList }), [record, inList]);
  const [selected, setSelected] = useState<string | null>(() => first(flow.nodes));
  useEffect(() => { setSelected(first(patternFlow(record).nodes)); }, [record.id]); // eslint-disable-line react-hooks/exhaustive-deps
  return <ProcessFlow label={label} record={flow} selected={selected} onSelect={setSelected}
    detail={node => <BoxDetail box={flow.boxes[node.id]} record={record} onInspect={onInspect} inList={inList} />} />;
}
