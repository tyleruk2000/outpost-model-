/**
 * One saved MCP run, step by step: the server it asked and its `tools/list` exchange; each
 * model call; each tool request with what the host checked and the exact `tools/call`
 * bytes; in code mode each program round (`CodeModeRun`); then the end, the answer and
 * the code's check. Choosing a model call opens its context (`ContextInspector`).
 */
import { type ReactNode, useEffect, useRef } from "react";
import { SummaryStrip } from "../../components/SummaryStrip";
import { formatCount } from "../../components/format";
import { type Call, isLeftRunning, isLive, type RunRecord } from "./api";
import { CodeModeRun } from "./CodeModeRun";
import { ContextInspector } from "./ContextInspector";
import { isProgram, isTool, type McpOverview, type McpRecord } from "./mcpApi";
import { SavedExchange } from "./McpExchange";
import { McpToolRow } from "./McpToolRow";
import { mcpRowId } from "./McpRunFlow";
import { count, endWord, LEFT_RUNNING, ms } from "./shared";

function CallRow({ id, call, selected, onInspect }: { id: string; call: Call; selected: boolean; onInspect: (n: number) => void }) {
  const asked = call.reply?.tool_calls?.length ?? 0;
  const text = call.reply?.content?.trim();
  return <li id={id} tabIndex={-1} className="ag-step ag-step--call selectable-card" aria-current={selected ? "step" : undefined}>
    <div className="ag-step__head">
      <span className="ag-step__tag">Model call {call.n}</span>
      <span className="ag-step__meta">read {count(call.usage?.prompt_eval_count)} tokens, wrote {count(call.usage?.eval_count)} (Ollama’s counts) · {ms(call.wall_ms)}
        {call.error ? ` · Ollama refused: ${call.error}` : call.done_reason && call.done_reason !== "stop" ? ` · stopped: ${call.done_reason}` : ""}
        {call.state === "sent" ? " · waiting for Ollama’s reply" : ""}</span>
      <button type="button" className="button button--small" data-no-explain="view" aria-pressed={selected}
        aria-label={`Inspect the context of call ${call.n}`} onClick={() => onInspect(call.n)}>Inspect context</button>
    </div>
    {asked > 0 ? <p className="ag-step__body">Asked for {asked === 1 ? "a tool" : `${asked} tools`} through the tools field{text ? `, and wrote: “${text.slice(0, 300)}”` : "."}</p>
      : text ? <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Reply text of call ${call.n}`}>{text.slice(0, 2000)}</pre>
        : call.state !== "sent" && !call.error && <p className="ag-step__body">Wrote no text.</p>}
  </li>;
}

const sourceWords = (record: McpRecord) => record.settings.source === "lab" ? "this lab’s records" : "the practice records";

/** `flow` is the run drawn as a process flow, put above the list of steps. */
export function McpRun({ record, overview, callN, onInspect, flow }: { record: McpRecord; overview: McpOverview; callN?: number; onInspect: (n: number) => void;
  flow?: ReactNode }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [record.id]);
  const calls = new Map(record.calls.map(c => [c.n, c]));
  const finished = !isLive(record);
  // Saved as running by a lab that stopped: a call sent then has no step, so the end says what became of it.
  const left = isLeftRunning(record);
  const out = left ? record.calls.filter(c => c.state === "sent") : [];
  const ended = left ? LEFT_RUNNING.end : record.state === "running" ? "Still running" : record.state === "failed" ? "Failed" : record.ended ? endWord[record.ended] : record.state;
  const exchanges = record.mcp?.exchanges ?? [];
  const listing = exchanges.find(e => e.method === "tools/list");
  const t = record.totals;
  const method = overview.methods[record.pattern]?.title ?? record.pattern;
  const server = record.mcp?.server;
  return <div className="ag-trajectory">
    <h3 ref={heading} tabIndex={-1}>{method} · run {record.repeat} of {record.of} · {record.model.name} · seed {record.settings.seed}</h3>
    <SummaryStrip label="This run in brief" items={[
      { label: "Check", value: !record.check ? (finished ? "Not checked" : "Not yet") : record.check.passed == null ? "Not checked" : record.check.passed ? "Passed" : "Failed",
        detail: "Code checks the answer and the calls the server answered" },
      { label: "Model calls", value: formatCount(record.calls.length), detail: `of ${record.settings.budget} allowed; counted by the lab` },
      { label: "MCP calls", value: formatCount(exchanges.filter(e => e.method === "tools/call").length), detail: "tools/call exchanges, counted by the lab" },
      ...(record.pattern === "code_mode" ? [{ label: "Programs", value: formatCount(record.steps.filter(s => isProgram(s) && s.state !== "no_program").length),
        detail: "Tried by the lab’s interpreter" }] : []),
      { label: "Ended", value: ended,
        detail: `${ms(t?.wall_ms)} on the lab’s clock` },
    ]} />
    <p className="ag-note">Server: {server ? <><code>{server.name}</code>{server.title ? ` (“${server.title}”)` : ""}</> : "it named none"}, serving {sourceWords(record)}, called in
      the lab’s own process with no network.{record.holds_lab_records ? " This run holds what this lab’s MCP server sent of your records (counts, settings, losses and public dataset names), saved in its folder." : ""}</p>
    {record.state === "failed" && <p className="note">This run failed in the lab’s own code{record.error ? `: ${[record.error.message, record.error.hint].filter(Boolean).join(" ")}` : "."} What happened
      before the failure is kept below.</p>}
    {flow}
    <ol className="ag-steps" aria-label="Every step, in order">
      {listing && <li id={mcpRowId(record.id, "discover")} tabIndex={-1} className="ag-step">
        <div className="ag-step__head"><span className="ag-step__tag">Discover</span> The client asked the server for its tools
          {record.mcp?.tools.length ? `: it listed ${record.mcp.tools.join(", ")}` : ""}.</div>
        <SavedExchange runId={record.id} entry={listing} />
      </li>}
      {record.steps.map((step, i) => {
        if (step.kind === "model_call") {
          const call = calls.get(step.call);
          return call ? <CallRow key={i} id={mcpRowId(record.id, i)} call={call} selected={callN === call.n} onInspect={onInspect} /> : null;
        }
        if (isProgram(step)) {
          const tools = record.steps.filter(isTool).filter(s => s.source === "program" && s.round === step.round && step.round != null);
          return <CodeModeRun key={i} id={mcpRowId(record.id, i)} record={record} step={step} tools={tools} reply={calls.get(step.call)?.reply?.content} finished={finished} />;
        }
        if (isTool(step)) return step.source === "program" ? null : <McpToolRow key={i} id={mcpRowId(record.id, i)} record={record} step={step} />;
        if (step.kind === "parse_error") return <li key={i} id={mcpRowId(record.id, i)} tabIndex={-1} className="ag-step"><div className="ag-step__head"><span className="ag-step__tag">Unreadable reply</span>
          <span className="ag-verdict ag-verdict--danger">{step.error}</span></div></li>;
        return null;
      })}
      <li id={mcpRowId(record.id, "end")} tabIndex={-1} className="ag-step ag-step--end">
        <div className="ag-step__head"><span className="ag-step__tag">End</span>
          {ended}
          {record.ended_detail && record.ended !== "answer" ? ` · ${record.ended_detail}` : ""}</div>
        {left && <p className="note">{LEFT_RUNNING.page} What it saved before then is listed above.
          {out.map(c => ` Call ${c.n} was sent and its reply was never saved, so its outcome is not known.`).join("")}</p>}
        {record.answer != null && <p className="ag-step__body"><strong>Final answer:</strong> {record.answer || "(empty)"}</p>}
        {record.check && (record.check.passed == null ? <p className="ag-verdict ag-verdict--warn">Not checked</p>
          : <p className={`ag-verdict ag-verdict--${record.check.passed ? "ok" : "danger"}`}>{record.check.passed ? "Passed the check" : "Failed the check"}</p>)}
        {record.check && <p className="ag-note">{record.check.rule}{record.check.reasons?.length ? ` ${record.check.reasons.join(" ")}` : ""}</p>}
        {t && <p className="ag-note">{formatCount(t.model_calls)} model calls and {formatCount(t.mcp_calls ?? 0)} MCP tool calls (counted by the lab);
          {" "}{formatCount(t.prompt_tokens)} prompt tokens read and {formatCount(t.output_tokens)} written (Ollama’s counts, added up); {ms(t.wall_ms)} on the lab’s clock.</p>}
      </li>
    </ol>
    {callN && <section className="ag-block" aria-labelledby="mcp-context">
      <h4 id="mcp-context">What was in the context of call {callN}</h4>
      {record.pattern === "code_mode" && <p className="ag-note">In code mode the system message holds the rules, the interpreter’s subset and the typed
        interface; each later user message is what a program printed or how it ended.</p>}
      <ContextInspector record={record as unknown as RunRecord} n={callN} />
    </section>}
  </div>;
}
