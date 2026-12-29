/**
 * One MCP run as a process flow, beside the same task by the other method when a saved run of
 * it can be compared (lab-e5i phase 4), drawn by `mcpFlow` from the saved records. The pair
 * is two lanes, tool calls first, each with its own model calls and MCP calls counted; a box's
 * detail says what the record holds for that step and, under the list of steps (`McpRun`),
 * links to the step's row there. The other method's run opens with "Open this run".
 *
 * Read again while a run goes (`useRun` polls while the record says running and stops when it
 * ends or this unmounts), the flow appends boxes and moves none, and the selection stays.
 */
import { useEffect, useMemo, useState } from "react";
import { ProcessFlow, flowKey } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import { formatCount } from "../../components/format";
import { shortId } from "../../components/recordNames";
import { ErrorState, Loading } from "../../components/StateViews";
import { isLeftRunning, type RunSummary, useRun } from "./api";
import { isTool, type McpMethod, type McpRecord, type McpToolStep, type ProgramStep } from "./mcpApi";
import { type McpBox, mcpPair, partnerDiffers, partnerOf } from "./mcpFlow";
import { count, ms, verdictWord } from "./shared";

/** The id of a row of the MCP run's list: "discover", the step's place in `record.steps`, or "end". The flow's detail links here. */
export const mcpRowId = (runId: string, step: number | "discover" | "end") => `mcp-step-${runId}-${step}`;

const json = (value: unknown) => typeof value === "string" ? value : JSON.stringify(value);

function BoxDetail({ box, run, opened, inList, onInspect, onOpen }: {
  box: McpBox | undefined; run: McpRecord; opened: boolean; inList: boolean; onInspect?: (n: number) => void; onOpen?: (id: string) => void;
}) {
  if (!box) return null;
  const row = box.kind === "discover" ? "discover" : box.kind === "call" ? box.step : box.kind === "tool" || box.kind === "program" ? box.step
    : box.kind === "program_tools" ? box.program : box.kind === "end" || box.kind === "check" ? "end" : null;
  // Focus scrolls the row into view and puts the keyboard there.
  const go = (id: string) => document.getElementById(id)?.focus();
  const link = opened && inList && row != null
    ? <p className="ag-note"><button type="button" className="button button--small" data-no-explain="view" onClick={() => go(mcpRowId(run.id, row))}>Show this step in the list</button></p>
    : !opened && onOpen ? <p className="ag-note"><button type="button" className="button button--small" data-no-explain="view"
      aria-label={`Open run ${shortId(run.id, "agentRun")}, the other method`} onClick={() => onOpen(run.id)}>Open this run</button></p> : null;
  const exchanges = run.mcp?.exchanges ?? [];
  if (box.kind === "discover") {
    const listing = exchanges.find(e => e.method === "tools/list");
    return <>
      <p className="ag-note">The client sent <code>tools/list</code> to the server{run.mcp?.tools.length ? `; it listed ${run.mcp.tools.join(", ")}` : ""}.</p>
      {listing && <p className="ag-note">Request {formatCount(listing.request_bytes)} bytes, reply {formatCount(listing.response_bytes)} bytes (MCP exchange {listing.n}).</p>}
      {link}
    </>;
  }
  if (box.kind === "call") {
    const { call } = box;
    return <>
      <p className="ag-note">{call.state === "sent" && isLeftRunning(run) ? "The lab stopped before its reply was saved, so whether Ollama answered it is not known."
        : call.state === "sent" ? "Its reply has not come back yet; the record holds its counts once it does."
        : `Read ${count(call.usage?.prompt_eval_count)} tokens, wrote ${count(call.usage?.eval_count)} (Ollama’s counts).`}</p>
      {call.reply?.content?.trim() && <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Reply text of call ${call.n}`}>{call.reply.content.trim().slice(0, 600)}</pre>}
      {opened && call.state !== "sent" && onInspect && <p className="ag-note"><button type="button" className="button button--small" data-no-explain="view"
        aria-label={`Inspect the context of call ${call.n}`} onClick={() => onInspect(call.n)}>Inspect context</button></p>}
      {link}
    </>;
  }
  if (box.kind === "tool") {
    const step = run.steps[box.step];
    if (!step || !isTool(step)) return <>{link}</>;
    return <>
      <p className="ag-note">Arguments: <code className="ag-wrap">{json(step.arguments)}</code></p>
      <p className="ag-note">{step.mcp != null ? `Sent to the server as MCP exchange ${step.mcp}.` : "Nothing was sent to the server."}</p>
      <p className="ag-note">Sent back to the model: <code className="ag-wrap">{step.content}</code></p>
      {link}
    </>;
  }
  if (box.kind === "program") {
    const step = run.steps[box.step] as ProgramStep;
    return <>
      {step.source != null && <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`The program of round ${step.round}`}>{step.source}</pre>}
      {step.steps != null && step.source != null && <p className="ag-note">{formatCount(step.steps)} steps counted by the interpreter.</p>}
      {step.message && <p className="ag-note">The interpreter’s words{step.line != null ? ` (line ${step.line})` : ""}: <q>{step.message}</q></p>}
      {step.printed ? <p className="ag-note">It printed: <code className="ag-wrap">{step.printed}</code></p> : null}
      {link}
    </>;
  }
  if (box.kind === "program_tools") {
    const steps = box.steps.map(i => run.steps[i] as McpToolStep);
    return <>
      <ol className="ag-list">{steps.map((s, i) => {
        const e = s.mcp != null ? exchanges.find(x => x.n === s.mcp) : undefined;
        return <li key={i}><code className="ag-wrap">{s.tool}({json(s.arguments)})</code>: {verdictWord[s.verdict]}{e ? `, ${ms(e.ms)} (MCP exchange ${e.n})` : ""}</li>;
      })}</ol>
      <p className="ag-note">Each result went to the program, not to the model: the model sees only what the program prints.</p>
      {link}
    </>;
  }
  if (box.kind === "check" && run.check) return <><p className="ag-note">{run.check.rule}{run.check.reasons?.length ? ` ${run.check.reasons.join(" ")}` : ""}</p>{link}</>;
  return <>{run.answer != null && <p className="ag-note"><strong>Final answer:</strong> {run.answer || "(empty)"}</p>}{link}</>;
}

/** The box to open first: the call still out, else the first that failed, else none. */
function first(nodes: FlowNode[]) {
  return nodes.find(n => n.state === "running")?.id ?? nodes.find(n => n.state === "failed")?.id ?? null;
}

export interface McpRunFlowProps {
  record: McpRecord;
  /** The saved runs, to find the other method's run of the same task. */
  runs: readonly RunSummary[];
  methods: Record<McpMethod, { title: string }>;
  label: string;
  /** The list of steps (`McpRun`) is under the flow: each box links to its row. */
  inList?: boolean;
  /** Only a run of the same batch is put beside it (the run going now). */
  sameBatch?: boolean;
  onInspect?: (n: number) => void;
  onOpen?: (id: string) => void;
}

export function McpRunFlow({ record, runs, methods, label, inList = false, sameBatch = false, onInspect, onOpen }: McpRunFlowProps) {
  const partnerId = partnerOf(record, runs, { sameBatch })?.id;
  const partner = useRun(partnerId);
  // The list of runs has no digest, question or tool list: a partner whose record differs in one is not put beside it.
  const theirs = partner.data && partner.data.id === partnerId ? partner.data as unknown as McpRecord : undefined;
  const differs = theirs ? partnerDiffers(record, theirs) : [];
  const other = theirs && !differs.length ? theirs : undefined;
  const records = useMemo(() => other ? [record, other] : [record], [record, other]);
  const lanes = useMemo(() => mcpPair(records, methods), [records, methods]);
  const [selected, setSelected] = useState<string | null>(null);
  const at = lanes.findIndex(l => l.run.id === record.id);
  const opening = first(lanes[at]!.record.nodes);
  useEffect(() => { setSelected(opening ? flowKey(at, opening, true) : null); }, [record.id, lanes.length]); // eslint-disable-line react-hooks/exhaustive-deps
  if (partnerId && partner.isPending) return <Loading label="Opening the same task by the other method" />;
  if (partnerId && partner.isError) return <ErrorState error={partner.error} retry={() => void partner.refetch()} />;
  const otherMethod = methods[record.pattern === "tool_loop" ? "code_mode" : "tool_loop"]?.title.toLowerCase() ?? "the other method";
  const matched = "Matched on the task and its question, the model and its digest, the server and the tools it listed, the settings and the seed.";
  // One pair's times say nothing about which method is faster in general: section 7 compares the saved runs of both methods.
  const onePair = "One pair’s times do not show which method is faster; section 7 compares the saved runs of both methods.";
  const otherWords = differs.length ? `The newest saved run by ${otherMethod} with the same task, model, server, settings and seed differs in ${
    differs.join(" and ")}, so it is not drawn beside this one.`
    : !other ? (sameBatch ? "" : `No saved run by ${otherMethod} has the same task, model, server, settings and seed yet: run Both to draw the two side by side.`)
      : other.group === record.group ? `The two runs are from the same batch, on the same seed. ${matched} ${onePair}`
        : `The other run is from another batch, made at another time: its times also depend on what else the computer was doing then. ${matched} ${onePair}`;
  return <div className="ag-stack">
    {otherWords && <p className="ag-note">{otherWords}</p>}
    <ProcessFlow label={label} lanes={lanes.map(({ title, record: flow }) => ({ title, record: flow }))} selected={selected} onSelect={setSelected}
      detail={(node, lane) => <BoxDetail box={lanes[lane]?.record.boxes[node.id]} run={lanes[lane]!.run} opened={lanes[lane]!.run.id === record.id}
        inList={inList} onInspect={onInspect} onOpen={onOpen} />} />
  </div>;
}
