/**
 * One saved run, step by step: each model call (who made it, tokens, time, why it stopped),
 * each tool request with the host's verdict and the result sent back, then the answer and
 * the code's check. Choosing a call opens what was in its context.
 */
import { useEffect, useRef } from "react";
import { formatCount } from "../../components/format";
import { type Call, isLeftRunning, type RunRecord, type Step } from "./api";
import { count, endWord, LEFT_RUNNING, ms, verdictWord } from "./shared";

const json = (value: unknown) => typeof value === "string" ? value : JSON.stringify(value);

/** The id of a row of the list: the step's place in `record.steps`, or "end". The flow's detail links here. */
export const stepRowId = (runId: string, step: number | "end") => `ag-step-${runId}-${step}`;

function CallRow({ id, call, selected, onInspect }: { id: string; call: Call; selected: boolean; onInspect: (n: number) => void }) {
  const asked = call.reply?.tool_calls?.length ?? 0;
  const text = call.reply?.content?.trim();
  return <li id={id} tabIndex={-1} className="ag-step ag-step--call selectable-card" aria-current={selected ? "step" : undefined}>
    <div className="ag-step__head">
      <span className="ag-step__tag">Model call {call.n}</span> <strong>{call.role}</strong>
      <span className="ag-step__meta"> · read {count(call.usage?.prompt_eval_count)} tokens, wrote {count(call.usage?.eval_count)} · {ms(call.wall_ms)}
        {call.error ? ` · Ollama refused: ${call.error}` : call.done_reason && call.done_reason !== "stop" ? ` · stopped: ${call.done_reason}` : ""}</span>
      <button type="button" className="button button--small" data-no-explain="view" aria-pressed={selected}
        aria-label={`Inspect the context of call ${call.n}`} onClick={() => onInspect(call.n)}>Inspect context</button>
    </div>
    {asked > 0 ? <p className="ag-step__body">Asked for {asked === 1 ? "a tool" : `${asked} tools`} through the tools field{text ? `, and wrote: “${text.slice(0, 300)}”` : "."}</p>
      : text ? <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Reply text of call ${call.n}`}>{text.slice(0, 2000)}</pre>
        : !call.error && <p className="ag-step__body">Wrote no text.</p>}
  </li>;
}

function ToolRow({ id, step }: { id: string; step: Extract<Step, { kind: "tool" }> }) {
  const ok = step.verdict === "ran";
  return <li id={id} tabIndex={-1} className="ag-step ag-step--tool">
    <div className="ag-step__head">
      <span className="ag-step__tag">{step.source === "fixed" ? "Code calls a tool" : "Tool request"}</span>
      <code>{step.tool}({json(step.arguments)})</code>
      <span className={`ag-verdict ag-verdict--${ok ? "ok" : step.verdict === "tool_error" || step.verdict === "server_error" || step.verdict === "not_run" ? "warn" : "danger"}`}>{verdictWord[step.verdict]}</span>
      {step.repeat && <span className="ag-verdict ag-verdict--warn">Same request as before</span>}
    </div>
    <p className="ag-step__body">{step.source === "text" ? "Read from the reply’s text (Action and Action Input). " : ""}Sent back to the model:{" "}
      <code className="ag-wrap">{step.content}</code></p>
  </li>;
}

export function Trajectory({ record, selectedCall, onInspect }: { record: RunRecord; selectedCall?: number; onInspect: (n: number) => void }) {
  const calls = new Map(record.calls.map(c => [c.n, c]));
  // Saved as running by a lab that stopped: a call sent then has no step, so the end says what became of it.
  const left = isLeftRunning(record);
  const out = left ? record.calls.filter(c => c.state === "sent") : [];
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [record.id]);
  return <div className="ag-trajectory">
    <h3 ref={heading} tabIndex={-1}>Run {record.repeat} of {record.of} · {record.model.name} · seed {record.settings.seed}</h3>
    <ol className="ag-steps" aria-label="Every step, in order">{record.steps.map((step, i) => {
      if (step.kind === "model_call") {
        const call = calls.get(step.call);
        return call ? <CallRow key={i} id={stepRowId(record.id, i)} call={call} selected={selectedCall === call.n} onInspect={onInspect} /> : null;
      }
      if (step.kind === "tool") return <ToolRow key={i} id={stepRowId(record.id, i)} step={step} />;
      if (step.kind === "plan") return <li key={i} id={stepRowId(record.id, i)} tabIndex={-1} className="ag-step"><div className="ag-step__head"><span className="ag-step__tag">Plan</span>
        {step.valid ? `${step.items!.length} steps, checked as JSON by the code` : "Not a JSON list of steps: the run cannot go on"}</div>
        {step.items && <ol className="ag-list">{step.items.map((item, j) => <li key={j}>{item}</li>)}</ol>}</li>;
      return <li key={i} id={stepRowId(record.id, i)} tabIndex={-1} className="ag-step"><div className="ag-step__head"><span className="ag-step__tag">Unreadable reply</span>
        <span className="ag-verdict ag-verdict--danger">{step.error}</span></div>
        <p className="ag-step__body">The host sent the model a note saying so, and the loop went on.</p></li>;
    })}
      <li id={stepRowId(record.id, "end")} tabIndex={-1} className="ag-step ag-step--end">
        <div className="ag-step__head"><span className="ag-step__tag">End</span> {left ? LEFT_RUNNING.end : record.ended ? endWord[record.ended] : record.state}
          {record.ended_detail && record.ended !== "answer" ? ` · ${record.ended_detail}` : ""}</div>
        {left && <p className="note">{LEFT_RUNNING.page} What it saved before then is listed above.
          {out.map(c => ` Call ${c.n} was sent and its reply was never saved, so its outcome is not known.`).join("")}</p>}
        {record.answer != null && <p className="ag-step__body"><strong>Final answer:</strong> {record.answer || "(empty)"}</p>}
        {record.check && (record.check.passed == null ? <p className="ag-verdict ag-verdict--warn">Not checked</p>
          : <p className={`ag-verdict ag-verdict--${record.check.passed ? "ok" : "danger"}`}>{record.check.passed ? "Passed the check" : "Failed the check"}</p>)}
        {record.check && <p className="ag-note">{record.check.rule}{record.check.reasons?.length ? ` ${record.check.reasons.join(" ")}` : ""}</p>}
        {record.totals && <p className="ag-note">{formatCount(record.totals.model_calls)} model calls, {formatCount(record.totals.prompt_tokens)} prompt tokens read
          and {formatCount(record.totals.output_tokens)} written (Ollama’s counts, added up), {ms(record.totals.wall_ms)} on the lab’s clock.</p>}
        {record.error && <p className="note">{[record.error.message, record.error.hint].filter(Boolean).join(" ")}</p>}
      </li>
    </ol>
  </div>;
}
