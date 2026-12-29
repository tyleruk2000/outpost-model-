/**
 * One round of code mode as it happened (`code_mode/pattern.py code_mode`): the model's
 * reply, the program taken from it with line numbers, how it ended in the interpreter's
 * own words, what it printed, the tool calls it made in order with their MCP bytes, and
 * the message that went back to the model. Everything is read from the saved record.
 */
import { formatCount } from "../../components/format";
import type { McpRecord, McpToolStep, ProgramState, ProgramStep } from "./mcpApi";
import { cappedWords, LIMIT_WORDS, programTone, programWord } from "./mcpWords";
import { McpToolRow } from "./McpToolRow";
import { isLeftRunning } from "./api";
import { LEFT_RUNNING, ms } from "./shared";

function Program({ step }: { step: ProgramStep }) {
  const lines = (step.source ?? "").split("\n");
  const at = step.line ?? null;
  return <div className="mcp-program" tabIndex={0} role="region" aria-label={`The program of round ${step.round}, ${lines.length} lines`}>
    <ol className="mcp-program__lines">
      {lines.map((line, i) => <li key={i} className={at === i + 1 ? "mcp-program__line mcp-program__line--at" : "mcp-program__line"}>
        <span className="mcp-program__number" aria-hidden="true">{i + 1}</span>
        <code className="mcp-program__code">{line || " "}</code>
        {at === i + 1 && <span className="mcp-program__mark">← line {at}: the interpreter stopped here</span>}
      </li>)}
    </ol>
  </div>;
}

export function CodeModeRun({ id, record, step, tools, reply, finished }: {
  id?: string; record: McpRecord; step: ProgramStep; tools: McpToolStep[]; reply: string | undefined; finished: boolean;
}) {
  // A step still "running" in a run that has ended did not finish (a failure in the lab's own code, or the lab stopped): never a spinner.
  const state: ProgramState = step.state === "running" && finished ? "error" : step.state;
  const unfinished = step.state === "running" && finished;
  const left = unfinished && isLeftRunning(record);
  const before = left ? "the lab stopped before the program ended" : "the run failed before the program ended";
  const heading = step.state === "no_program" ? `Model call ${step.call}: no program` : `Program, round ${step.round} (from model call ${step.call})`;
  return <li id={id} tabIndex={id ? -1 : undefined} className="ag-step mcp-round">
    <div className="ag-step__head">
      <span className="ag-step__tag">{heading}</span>
      <span className={`ag-verdict ag-verdict--${left ? "warn" : unfinished ? "danger" : programTone[state]}`}>
        {left ? LEFT_RUNNING.step : unfinished ? "Did not finish: the run failed while it ran" : programWord[state]}{state === "limit" && step.limit ? ` (${LIMIT_WORDS[step.limit] ?? step.limit})` : ""}</span>
      {step.state !== "no_program" && step.wall_ms != null && <span className="ag-step__meta">
        {formatCount(step.steps ?? 0)} steps counted by the interpreter · {formatCount(step.answered ?? 0)} tool calls answered · {ms(step.wall_ms)} on the lab’s clock</span>}
    </div>
    {reply != null && <details className="ag-block"><summary>The model’s reply that held {step.source == null ? "no program" : "it"} (model call {step.call})</summary>
      <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`The reply of model call ${step.call}`}>{reply || "(empty)"}</pre></details>}
    {step.source == null ? <p className="ag-step__body">The reply held {step.blocks ? `${step.blocks} fenced ${step.blocks === 1 ? "block" : "blocks"}, none of them a program by the extraction rule`
      : "no fenced block"}{step.unclosed ? ", and a fence opened and never closed" : ""}. As this was the first reply, the run ended: the lab’s interpreter ran nothing.</p>
      : <>
        <p className="ag-step__body">The program taken from the reply by the extraction rule ({lines(step.source)} lines){step.blocks > 1 ? `; the reply held ${step.blocks} fenced blocks and only this one was run` : ""}:</p>
        <Program step={step} />
      </>}
    {record.code_mode?.extraction && <details className="ag-block"><summary>The extraction rule this run used</summary>
      <p>{record.code_mode.extraction}</p></details>}
    {step.message && <div className="ag-stack">
      <p className="ag-sub"><strong>{step.state === "crashed" ? "The host’s words" : "The interpreter’s own words"}</strong>{step.line != null ? ` (line ${step.line})` : ""}</p>
      <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`How program ${step.round} ended`}>{step.message}</pre>
    </div>}
    {unfinished && !left && <p className="note">{record.error ? [record.error.message, record.error.hint].filter(Boolean).join(" ") : "The run ended with a failure in the lab’s own code while this program ran."}
      {" "}Its record was left as it was when the failure happened.</p>}
    {step.source != null && step.state !== "refused" && step.state !== "not_called" && <div className="ag-stack">
      <p className="ag-sub"><strong>What it printed</strong></p>
      {unfinished && !step.printed ? <p className="ag-note">Not recorded: {before}.</p>
        : step.printed ? <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`What program ${step.round} printed`}>{step.printed}</pre>
        : <p className="ag-note">Nothing.</p>}
    </div>}
    {step.source != null && <div className="ag-stack">
      <p className="ag-sub"><strong>The tool calls it made, in order</strong> ({tools.length})</p>
      {tools.length ? <ol className="ag-steps">{tools.map((tool, i) => <McpToolRow key={i} record={record} step={tool} />)}</ol>
        : <p className="ag-note">{step.state === "refused" ? "None: a refused program does not run, so it calls nothing."
          : step.state === "not_called" ? "None: the program only defined functions and called none of them, so it was not run." : "None."}</p>}
      {!!step.unfinished_calls && <p className="note">{step.unfinished_calls === 1 ? "One tool call was" : `${step.unfinished_calls} tool calls were`} still
        running when the lab stopped waiting for it (up to 30 seconds). A running tool call cannot be stopped: it finishes in the background and its
        result is thrown away.</p>}
    </div>}
    {step.source != null && <div className="ag-stack">
      <p className="ag-sub"><strong>What went back to the model</strong></p>
      {step.sent != null ? <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Sent to the model after program ${step.round}`}>{step.sent}</pre>
        : <p className="ag-note">{step.state === "stopped" ? "Nothing: Stop was pressed, so no further message was sent."
          : unfinished ? `Nothing: ${before}.` : "Nothing yet."}</p>}
      {step.capped && <p className="ag-note">{cappedWords(step.capped)}</p>}
    </div>}
    {step.enforced && step.state !== "no_program" && step.state !== "refused" && step.state !== "not_called" && <p className="ag-note">Operating-system limits the program’s process set:
      CPU time {step.enforced.cpu ? "yes" : "no"}, memory {step.enforced.memory ? "yes" : "no (the lab sets one only on Linux; macOS enforces none)"}.</p>}
  </li>;
}

const lines = (text: string) => text.split("\n").length;
