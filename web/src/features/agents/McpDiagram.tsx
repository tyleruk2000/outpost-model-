/**
 * The two ways an agent uses an MCP server's tools, drawn from what the lab's code does
 * (`agents/mcp_client.py`, `mcp_tools.py`, `code_mode/pattern.py`): a drawing with a text
 * alternative, and the same steps as a table. Nothing in it is measured.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";

const W = 150, GAP = 22, H = 52;

type Box = [string, string];
const LOOP: Box[] = [["The records", "(practice or this lab's)"], ["MCP server", "tools/list, tools/call"], ["MCP client and host", "(this tab's code)"],
  ["Request to the model", "tools in its tools field"], ["The model", "(Ollama on this computer)"]];
const CODE: Box[] = [["The records", "(practice or this lab's)"], ["MCP server", "tools/list, tools/call"], ["The lab's interpreter", "runs the program"],
  ["Request to the model", "typed interface in it"], ["The model", "writes one program"]];

function Row({ boxes, y, back, label }: { boxes: Box[]; y: number; back: string; label: string }) {
  return <g aria-hidden="true">
    <text className="ag-node__state" x={8} y={y - 8}>{label}</text>
    {boxes.map(([one, two], i) => <g key={one}>
      <rect className="ag-node__box" x={8 + i * (W + GAP)} y={y} width={W} height={H} rx={4} />
      <text className="ag-node__label" x={16 + i * (W + GAP)} y={y + 22}>{one}</text>
      <text className="ag-diagram__note" x={16 + i * (W + GAP)} y={y + 40}>{two}</text>
      {i < boxes.length - 1 && <line className="ag-diagram__edge ag-diagram__edge--taken" x1={8 + W + i * (W + GAP)} y1={y + H / 2}
        x2={8 + (i + 1) * (W + GAP)} y2={y + H / 2} />}
    </g>)}
    <path className="ag-diagram__edge ag-diagram__edge--loop" fill="none"
      d={`M ${8 + 4 * (W + GAP) + W / 2} ${y + H} V ${y + H + 18} H ${8 + 2 * (W + GAP) + W / 2} V ${y + H}`} />
    <text className="ag-diagram__note" x={8 + 2 * (W + GAP) + W / 2 + 8} y={y + H + 32}>{back}</text>
  </g>;
}

export function McpDiagram() {
  const width = 8 + 5 * W + 4 * GAP + 8;
  return <figure className="ag-figure">
    <figcaption><strong>Two ways to use the same tools</strong> (a drawing of what the lab’s code does, not measured data)</figcaption>
    <TableScroll label="Two ways to use the same tools, drawn">
      <svg className="mcp-diagram" width={width} height={250} viewBox={`0 0 ${width} 250`} role="img"
        aria-label={"Top row, tool calls: the records are read by the MCP server; the MCP client asks it with tools/list and tools/call; "
          + "the host puts the tools in the request's tools field; the model asks for a tool; the host checks it, calls the server, "
          + "and puts the result in the next request. Bottom row, code mode: the same server and client; the host writes the tool list "
          + "as a typed interface in the request; the model writes one program; the lab's interpreter runs it, and each tool call it makes "
          + "goes through the host to the server; only what the program printed goes into the next request."}>
        <Row boxes={LOOP} y={24} label="Tool calls: one round per request for tools" back="tool result goes into the next request" />
        <Row boxes={CODE} y={150} label="Code mode: one program makes the calls" back="the program’s calls; only what it printed goes back" />
      </svg>
    </TableScroll>
    <TableScroll label="The two ways, step by step">
      <table className="data-table teaching-table ag-table">
        <caption>The same drawing as a table</caption>
        <thead><tr><th scope="col">Step</th><th scope="col">Tool calls</th><th scope="col">Code mode</th></tr></thead>
        <tbody>
          <tr><th scope="row">1. Discover</th><td colSpan={2}>The client sends <code>tools/list</code> to the MCP server and keeps the reply: each tool’s name, description and the shape of its arguments and its result.</td></tr>
          <tr><th scope="row">2. Offer the tools</th><td>Each tool becomes an entry of Ollama’s <code>tools</code> field.</td>
            <td>The whole list becomes a <GlossaryTerm term="Typed interface">typed interface</GlossaryTerm>, function signatures with docstrings, in the system message. No <code>tools</code> field is sent.</td></tr>
          <tr><th scope="row">3. The model writes</th><td>A reply asking for one or more tools by name, with arguments.</td>
            <td>A reply holding one short program in a fenced block.</td></tr>
          <tr><th scope="row">4. The host acts</th><td>Checks each request (a tool this server listed, arguments that fit its schema), then sends <code>tools/call</code>.</td>
            <td>Runs the program in the lab’s interpreter in a separate process. Each tool call the program makes gets the same checks and the same <code>tools/call</code>.</td></tr>
          <tr><th scope="row">5. What goes back to the model</th><td>Each tool result’s text, in the next request.</td>
            <td>Only what the program printed, or why it stopped. The tool results go to the program; the model sees them only as far as the program prints them.</td></tr>
          <tr><th scope="row">6. Until</th><td colSpan={2}>A reply with no tool request (tool calls) or no program after one was tried (code mode) is the answer; the call budget ends it otherwise. Code checks the answer.</td></tr>
        </tbody>
      </table>
    </TableScroll>
  </figure>;
}
