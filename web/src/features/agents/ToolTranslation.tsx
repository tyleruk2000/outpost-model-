/**
 * What `tools/list` gave and what it becomes: the tools as the server listed them, then
 * each tool three ways (the MCP entry, the Ollama `tools` entry the tool loop sends, the
 * code-mode signature), then the whole tools field and the whole typed interface. The
 * translation is the server's (`agents/mcp_tools.py ollama_tool`,
 * `agents/code_mode/interface.py typed_interface`), returned by the list route; this page
 * only lays it out.
 */
import { useState } from "react";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { formatBytes } from "../../components/format";
import type { McpListed, McpToolEntry } from "./mcpApi";

const TOOLS_SPEC = "https://modelcontextprotocol.io/specification/2026-07-28/server/tools";

/** The typed interface cut into one block per tool (the server joins them with two blank lines). */
export function signatureBlocks(text: string | null): Map<string, string> {
  const blocks = new Map<string, string>();
  for (const block of (text ?? "").trimEnd().split("\n\n\n")) {
    const name = /^def (\w+)\(/.exec(block)?.[1];
    if (name) blocks.set(name, block);
  }
  return blocks;
}

const typeOf = (rule: { type?: string | string[] } | undefined) => Array.isArray(rule?.type) ? rule!.type.join(" or ") : rule?.type ?? "any";
const utf8 = (value: unknown) => new TextEncoder().encode(JSON.stringify(value)).length;

function Arguments({ tool }: { tool: McpToolEntry }) {
  const properties = Object.entries(tool.inputSchema?.properties ?? {});
  const required = new Set(tool.inputSchema?.required ?? []);
  if (!properties.length) return <>None</>;
  return <ul className="ag-list">{properties.map(([name, rule]) => <li key={name}><code>{name}</code> ({typeOf(rule)}{required.has(name) ? ", needed" : ", optional"})
    {rule?.description ? `: ${rule.description}` : ""}</li>)}</ul>;
}

/** The fields of a listed tool and where each goes in the two methods, as the server's code writes them. */
const FIELD_ROWS: [string, string, string][] = [
  ["name", "function.name", "The function’s name"],
  ["title", "Not sent", "Not used"],
  ["description", "function.description", "The docstring’s first lines"],
  ["inputSchema", "function.parameters, unchanged", "The arguments: each name and type, needed ones first, an optional one written = None, and each description under Arguments"],
  ["outputSchema", "Not sent", "The Returns block; when its only field is a list, the function is written -> list and the program gets the list itself"],
  ["annotations", "Not sent", "Not used"],
];

export function ToolTranslation({ listed }: { listed: McpListed }) {
  const [chosen, setChosen] = useState(listed.tools[0]?.name ?? "");
  const signatures = signatureBlocks(listed.interface);
  const tool = listed.tools.find(t => t.name === chosen) ?? listed.tools[0];
  const ollama = listed.ollama_tools.find(t => t.function.name === tool?.name);
  return <div className="ag-stack">
    <TableScroll label="The tools as the server listed them">
      <table className="data-table teaching-table ag-table mcp-table--tools">
        <caption>The tools as the server listed them ({listed.tools.length})</caption>
        <thead><tr><th scope="col">Name</th><th scope="col">Title</th><th scope="col">Description</th><th scope="col">Arguments</th>
          <th scope="col">Result fields (output schema)</th><th scope="col">Annotations (the server’s claim)</th><th scope="col">Entry size</th></tr></thead>
        <tbody>{listed.tools.map(t => {
          const output = Object.keys((t.outputSchema as { properties?: Record<string, unknown> } | undefined)?.properties ?? {});
          return <tr key={t.name}>
            <th scope="row"><code>{t.name}</code></th>
            <td>{t.title ?? "None"}</td>
            <td>{t.description ?? "None"}</td>
            <td><Arguments tool={t} /></td>
            <td>{output.length ? output.map(k => <code key={k} className="mcp-chip">{k}</code>) : "No output schema"}</td>
            <td>{t.annotations ? Object.entries(t.annotations).map(([k, v]) => <span key={k} className="mcp-chip"><code>{k}</code>: {String(v)}</span>) : "None"}</td>
            <td className="data-table__num">{formatBytes(utf8(t))}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <p className="ag-note">Entry size is the entry written as compact JSON in UTF-8, worked out in this page from the reply. The annotations
      (read-only, not destructive and so on) are what the server says about its own tools; the host here does not rely on them. The MCP
      specification says clients “MUST consider tool annotations to be untrusted unless they come from trusted servers”
      (<a href={TOOLS_SPEC}>MCP specification 2026-07-28, Tools</a>, as quoted in the lab’s design, read 26 December 2026).</p>

    <h3>The same tool, three ways</h3>
    <p>The tool loop sends each tool to Ollama as a <GlossaryTerm term="Tool definition">tool definition</GlossaryTerm>; code mode writes it as a
      function of the <GlossaryTerm term="Typed interface">typed interface</GlossaryTerm>. Where each field of the server’s entry goes:</p>
    <TableScroll label="Where each field of a listed tool goes">
      <table className="data-table teaching-table ag-table">
        <caption>Where each field of a listed tool goes</caption>
        <thead><tr><th scope="col">Field in tools/list</th><th scope="col">Tool calls: Ollama’s tools field</th><th scope="col">Code mode: the typed interface</th></tr></thead>
        <tbody>{FIELD_ROWS.map(([field, loop, code]) => <tr key={field}>
          <th scope="row"><code>{field}</code></th>
          <td className={loop === "Not sent" ? "mcp-dropped" : undefined}>{loop === "Not sent" ? <strong>Not sent</strong> : <code>{loop}</code>}</td>
          <td className={code === "Not used" ? "mcp-dropped" : undefined}>{code === "Not used" ? <strong>Not used</strong> : code}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <div className="ag-choices" role="group" aria-label="Choose a tool to see it three ways">
      {listed.tools.map(t => <button key={t.name} type="button" className="button button--small" data-no-explain="selection"
        aria-pressed={t.name === tool?.name} onClick={() => setChosen(t.name)}>{t.name}</button>)}
    </div>
    {tool && <div className="mcp-three">
      <div className="ag-stack"><p className="ag-sub"><strong>1. The MCP entry, as the server sent it</strong></p>
        <pre className="ag-pre" tabIndex={0} aria-label={`The MCP entry of ${tool.name}`}>{JSON.stringify(tool, null, 2)}</pre></div>
      <div className="ag-stack"><p className="ag-sub"><strong>2. Tool calls: the entry of Ollama’s tools field</strong></p>
        <pre className="ag-pre" tabIndex={0} aria-label={`The Ollama tools entry of ${tool.name}`}>{ollama ? JSON.stringify(ollama, null, 2) : "This tool is not offered: its entry has no name or input schema the host can read."}</pre>
        <p className="ag-note">Left out: {["title", "outputSchema", "annotations"].filter(k => k in tool).map((k, i) => <span key={k}>{i ? ", " : ""}<code>{k}</code></span>)}. Ollama’s tools field has no place for them.</p></div>
      <div className="ag-stack"><p className="ag-sub"><strong>3. Code mode: its function in the typed interface</strong></p>
        <pre className="ag-pre" tabIndex={0} aria-label={`The code-mode signature of ${tool.name}`}>{signatures.get(tool.name) ?? "No signature: the server's list could not be written as a typed interface."}</pre></div>
    </div>}
    <details className="ag-block"><summary>The whole tools field the tool loop sends ({formatBytes(utf8(listed.ollama_tools))} as compact JSON)</summary>
      <pre className="ag-pre" tabIndex={0} aria-label="The whole tools field">{JSON.stringify(listed.ollama_tools, null, 2)}</pre></details>
    <details className="ag-block"><summary>The whole typed interface code mode sends, in the system message
      ({listed.interface == null ? "none" : `${listed.interface.trimEnd().split("\n").length} lines`})</summary>
      <pre className="ag-pre" tabIndex={0} aria-label="The whole typed interface">{listed.interface ?? "None: a tool or argument name here cannot be offered to a program (a built-in's name, a Python keyword or a name with two underscores)."}</pre></details>
  </div>;
}
