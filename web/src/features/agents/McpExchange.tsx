/**
 * One MCP exchange as it happened: the exact request bytes the lab's client sent and the
 * exact reply bytes the server sent back, readable and copyable, with the same JSON laid
 * out for reading beside them. A saved run's bytes are read from its folder (checked
 * against the SHA-256 in its record) only when the disclosure is opened.
 */
import { useState } from "react";
import { ErrorState, Loading } from "../../components/StateViews";
import { formatBytes } from "../../components/format";
import { type McpExchangeEntry, mcpBytesPath, useMcpBytes } from "./mcpApi";
import { ms } from "./shared";

/** The JSON laid out with two-space indents, or null when the text is not JSON. */
export function laidOut(text: string): string | null {
  try { return JSON.stringify(JSON.parse(text), null, 2); } catch { return null; }
}

function Side({ title, text, label }: { title: string; text: string; label: string }) {
  const readable = laidOut(text);
  return <div className="ag-stack">
    <p className="ag-sub"><strong>{title}</strong></p>
    <pre className="ag-pre ag-pre--short mcp-bytes" tabIndex={0} aria-label={`${label}, exact bytes`}>{text}</pre>
    {readable != null && readable !== text && <details className="ag-block"><summary>The same JSON laid out for reading (spaces added; not the bytes sent)</summary>
      <pre className="ag-pre" tabIndex={0} aria-label={`${label}, laid out`}>{readable}</pre></details>}
  </div>;
}

const headerLines = (headers: Record<string, string>) => Object.entries(headers).map(([k, v]) => `${k}: ${v}`).join("\n");

/** Both sides of an exchange whose text the page already has (the tool list just asked for). */
export function ExchangeText({ request, response, headers, status, requestBytes, responseBytes, what }: {
  request: string; response: string; headers: Record<string, string>; status: number; requestBytes: number; responseBytes: number; what: string;
}) {
  return <div className="mcp-exchange">
    <div className="ag-stack">
      <p className="ag-note">The request’s headers, as the client set them (an HTTP client would send them; here they go to the handler in the lab’s own process):</p>
      <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Headers of ${what}`}>{headerLines(headers)}</pre>
    </div>
    <div className="mcp-exchange__sides">
      <Side title={`Request: ${formatBytes(requestBytes)}`} text={request} label={`Request of ${what}`} />
      <Side title={`Reply: ${formatBytes(responseBytes)}, HTTP ${status}`} text={response} label={`Reply of ${what}`} />
    </div>
  </div>;
}

/** One saved exchange of a run, its bytes read when opened. */
export function SavedExchange({ runId, entry }: { runId: string; entry: McpExchangeEntry }) {
  const [open, setOpen] = useState(false);
  const request = useMcpBytes(runId, entry.n, "request", open);
  const response = useMcpBytes(runId, entry.n, "response", open);
  const what = `MCP exchange ${entry.n}`;
  return <details className="ag-block" onToggle={event => setOpen((event.target as HTMLDetailsElement).open)}>
    <summary>MCP exchange {entry.n}: <code>{entry.method}</code>{entry.tool ? <> <code>{entry.tool}</code></> : null}, the exact bytes
      ({formatBytes(entry.request_bytes)} sent, {formatBytes(entry.response_bytes)} back, HTTP {entry.status}, {ms(entry.ms)} in the handler)</summary>
    {open && (request.isPending || response.isPending) && <Loading label="Reading the saved bytes" />}
    {request.isError && <ErrorState error={request.error} retry={() => void request.refetch()} />}
    {response.isError && <ErrorState error={response.error} retry={() => void response.refetch()} />}
    {request.data != null && response.data != null && <>
      <ExchangeText request={request.data} response={response.data} headers={entry.headers} status={entry.status}
        requestBytes={entry.request_bytes} responseBytes={entry.response_bytes} what={what} />
      <p className="ag-note">Read from the run’s folder and checked against the SHA-256 saved in its record
        (request <code className="ag-wrap">{entry.request_sha256.slice(0, 12)}</code>…, reply <code className="ag-wrap">{entry.response_sha256.slice(0, 12)}</code>…).
        The saved files: <a href={mcpBytesPath(runId, entry.n, "request")}>request</a>, <a href={mcpBytesPath(runId, entry.n, "response")}>reply</a>.</p>
    </>}
  </details>;
}
