/**
 * One tool request of an MCP run, by the model (tool calls) or by its program (code mode):
 * what the host checked before anything was sent (`mcp_tools.McpTools.run`), its verdict,
 * the `tools/call` exchange's exact bytes, and what went back.
 */
import type { McpRecord, McpToolStep } from "./mcpApi";
import { SavedExchange } from "./McpExchange";
import { cappedWords } from "./mcpWords";
import { verdictWord } from "./shared";

const json = (value: unknown) => typeof value === "string" ? value : JSON.stringify(value);

/** What the host checked, in the order `McpTools.run` checks it, for this verdict. */
export function hostChecked(step: McpToolStep): string {
  if (step.verdict === "unknown_tool") return `Refused by the host before anything was sent: this server listed no tool called ${String(step.tool)} in this run.`;
  if (step.verdict === "bad_arguments") return "Refused by the host before anything was sent: the arguments do not fit the input schema the server listed for this tool.";
  if (step.mcp == null) return "Nothing was sent to the server.";
  return `Before sending, the host checked that ${step.tool} is a tool this server listed in this run and that the arguments fit its listed input schema; then it sent tools/call (MCP exchange ${step.mcp}).`;
}

export function McpToolRow({ id, record, step }: { id?: string; record: McpRecord; step: McpToolStep }) {
  const tone = step.verdict === "ran" ? "ok" : step.verdict === "server_error" ? "warn" : "danger";
  const entry = step.mcp != null ? record.mcp?.exchanges.find(e => e.n === step.mcp) : undefined;
  const program = step.source === "program";
  return <li id={id} tabIndex={id ? -1 : undefined} className="ag-step ag-step--tool">
    <div className="ag-step__head">
      <span className="ag-step__tag">{program ? "The program calls a tool" : "Tool request"}</span>
      <code>{step.tool}({json(step.arguments)})</code>
      <span className={`ag-verdict ag-verdict--${tone}`}>{verdictWord[step.verdict]}</span>
      {step.repeat && <span className="ag-verdict ag-verdict--warn">Same request as before</span>}
    </div>
    <p className="ag-step__body">{hostChecked(step)}</p>
    {step.error && step.verdict !== "ran" && <p className="ag-step__body">{step.verdict === "server_error" ? "The server’s words: " : "The words: "}<q>{step.error}</q></p>}
    {entry && <SavedExchange runId={record.id} entry={entry} />}
    {program
      ? <p className="ag-step__body">{step.verdict === "ran" ? <>Went to the program, not straight to the model (the model sees only what the program prints): the server’s
        structured content (for a list tool, the one list inside it):{" "}
        <code className="ag-wrap">{json(step.result)}</code></> : <>The program got the tool’s failure, in the words above, and the program ended there. What the
        model was told of it is under What went back to the model, in this program’s round.</>}</p>
      : <p className="ag-step__body">Sent back to the model: <code className="ag-wrap">{step.content}</code></p>}
    {step.capped && <p className="ag-note">{cappedWords(step.capped)}</p>}
  </li>;
}
