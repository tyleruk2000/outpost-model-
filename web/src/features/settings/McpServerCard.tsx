/**
 * Settings card for the lab's MCP server (`/mcp`, server/modellab/mcp_server/endpoint.py):
 * what switching it on gives and never gives, the switch, who may call it, the address,
 * how to point a program at it, and the in-memory log of calls (`GET /api/mcp-server`).
 *
 * The page only reads the lab's own two routes and changes the switch through
 * `PUT /api/settings`; it never calls `/mcp` or contacts any program.
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { LabSettings, McpCall, McpServerState } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatTime } from "../../components/format";
import { guideHref } from "../../content/guideSlugs";

const settingsKey = ["settings"] as const;
const stateKey = ["settings", "mcp-server"] as const;
/** How often the log is read again while the switch is on and the page is open. */
const REFRESH_MS = 5000;

const LIST_BODY = JSON.stringify({
  jsonrpc: "2.0", id: 1, method: "tools/list",
  params: { _meta: { "io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {} } },
});

/** A `curl` command that lists the tools (the end-to-end spec sends the same request). */
export function curlExample(address: string, token: boolean): string {
  return [
    `curl -s ${address}`,
    "  -H 'Content-Type: application/json'",
    "  -H 'MCP-Protocol-Version: 2026-07-28'",
    "  -H 'Mcp-Method: tools/list'",
    ...(token ? ["  -H 'Authorization: Bearer <access token>'"] : []),
    `  -d '${LIST_BODY}'`,
  ].join(" \\\n");
}

function whoMayCall(state: McpServerState): string {
  if (!state.network) return "Who can call it: programs on this computer. Requests from web pages, through a proxy or from other computers are refused.";
  if (state.token_required) return "Who can call it: programs on this computer, and programs on other computers that send the lab’s access token as Authorization: Bearer. Requests from web pages or through a proxy are refused.";
  return "Who can call it: only programs on this computer. The lab is in network mode without an access token, so other computers are refused, and so are requests from web pages or through a proxy.";
}

function outcomeText(call: McpCall): string {
  return call.reason ? `${call.outcome}: ${call.reason}` : call.outcome;
}

function CallLog({ state }: { state: McpServerState }) {
  return (
    <>
      <h3 className="section__title" id="mcp-calls">Calls since the lab started</h3>
      <p className="section__note">
        The last {state.kept} calls, refusals and switch changes, newest first. Kept in memory only: restarting the lab clears it. What a program sent is shown as text, cut short.
      </p>
      {state.calls.length === 0
        ? <Empty title="No program has called the MCP server since the lab started" hint={state.enabled ? "Calls appear here as they arrive." : "Switch it on, then point a program at the address above."} />
        : <TableScroll label="Calls since the lab started">
          <table className="data-table settings-calls">
            <caption className="visually-hidden">Calls since the lab started</caption>
            <thead>
              <tr>
                <th scope="col">Time</th><th scope="col">From</th><th scope="col">Method</th><th scope="col">Tool</th>
                <th scope="col">Arguments</th><th scope="col">Result</th><th scope="col">Status</th>
                <th scope="col">Bytes</th><th scope="col">Milliseconds</th>
              </tr>
            </thead>
            <tbody>
              {state.calls.map((call, index) => (
                <tr key={`${call.at}-${index}`}>
                  <td>{formatTime(call.at)}</td>
                  <td>{call.from}</td>
                  <td>{call.method === null ? "–" : <code>{call.method}</code>}</td>
                  <td>{call.tool === null ? "–" : <code>{call.tool}</code>}</td>
                  <td>{call.arguments === null ? "–" : <code className="settings-calls__wide">{call.arguments}</code>}</td>
                  <td><span className="settings-calls__wide">{outcomeText(call)}</span></td>
                  <td>{call.status ?? "–"}</td>
                  <td>{call.bytes}</td>
                  <td>{call.ms}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>}
    </>
  );
}

export function McpServerCard() {
  const client = useQueryClient();
  const settings = useQuery({
    queryKey: settingsKey,
    queryFn: ({ signal }) => api.get<LabSettings>("/api/settings", { signal }),
  });
  const state = useQuery({
    queryKey: stateKey,
    queryFn: ({ signal }) => api.get<McpServerState>("/api/mcp-server", { signal }),
    refetchInterval: (query) => query.state.data?.enabled ? REFRESH_MS : false,
  });
  const change = useMutation({
    mutationFn: (enabled: boolean) => api.put<LabSettings>("/api/settings", { mcp_server: enabled }),
    onSuccess: (saved) => {
      client.setQueryData(settingsKey, saved);
      void client.invalidateQueries({ queryKey: stateKey });
    },
  });
  const on = settings.data?.mcp_server;
  const localAddress = new URL("http://127.0.0.1/mcp");
  localAddress.port = window.location.port;
  const address = state.data?.network ? new URL("/mcp", window.location.origin).href : localAddress.href;
  return (
    <section className="section settings-card" aria-labelledby="settings-mcp-server">
      <h2 id="settings-mcp-server" className="section__title">MCP server for other programs</h2>
      <p>
        A program that speaks <Link to={guideHref("docs/glossary.md", "mcp-model-context-protocol")}>MCP</Link> (the Model Context Protocol), such as a desktop assistant or an editor, can ask an MCP server for the tools it offers and then call them. Switched on, the lab’s MCP server lets such a program read the names, settings and recorded losses of your runs and the counts of your datasets. It never gives dataset text, file paths, source addresses, generated samples or the name of a private dataset. Its four tools only read: none can change, start or delete anything, or switch the server on or off.
      </p>
      <p className="note">Whatever program you connect may send the answers to a model in the cloud.</p>
      {(state.isPending || settings.isPending) && <Loading label="Loading the MCP server’s state" />}
      {state.isError && <ErrorState error={state.error} retry={() => void state.refetch()} />}
      {settings.isError && <ErrorState error={settings.error} retry={() => void settings.refetch()} />}
      {state.data && <>
        <p id="mcp-server-who">
          {whoMayCall(state.data)} Each address may send a burst of 20 requests, then 60 a minute.
          {state.data.container && !state.data.network && " The lab is running in a container: a program on the computer that runs the container usually reaches it from the container’s network rather than as this computer, and is then refused, so only programs inside the container can call it."}
        </p>
        {settings.data && <Explained id="settings.mcp_server.switch">
          {control => <label className="choice">
            <input type="checkbox" role="switch" {...control} checked={on === true} aria-disabled={change.isPending || undefined}
              aria-label="MCP server" aria-describedby={`mcp-server-who ${control["aria-describedby"]}`} onChange={(event) => {
                if (!change.isPending) change.mutate(event.target.checked);
              }} />
            MCP server {on ? "on" : "off"}
          </label>}
        </Explained>}
        {change.isPending && <Loading label="Saving the setting" />}
        {change.isError && <ErrorState error={change.error} />}
        <dl className="facts"><div><dt>MCP server address</dt><dd><code>{address}</code></dd></div></dl>
        <details className="settings-connection">
          <summary>How to connect a program</summary>
          <p>The lab never runs these commands or contacts any program: you run them yourself, on {state.data.network ? "a computer that can reach the address" : "this computer"}.</p>
          <p>List the tools with <code>curl</code>:</p>
          <pre className="settings-command" tabIndex={0}>{curlExample(address, state.data.network && state.data.token_required)}</pre>
          <p>Add the server to Claude Code:</p>
          <pre className="settings-command" tabIndex={0}>{`claude mcp add --transport http model-lab ${address}`}</pre>
          {state.data.network && state.data.token_required && <p>From another computer, the program must also send the header <code>Authorization: Bearer</code> with the lab’s access token. How to add a header depends on the program: see its own documentation.</p>}
          <p>The program then sees four tools, <code>list_runs</code>, <code>get_run</code>, <code>list_datasets</code> and <code>get_dataset</code>. Each answer is JSON, given both as structured content and as text.</p>
        </details>
        <CallLog state={state.data} />
      </>}
    </section>
  );
}
