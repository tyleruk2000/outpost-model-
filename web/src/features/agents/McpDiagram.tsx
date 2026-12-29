/**
 * The two ways an agent uses an MCP server's tools, drawn from what the lab's code does
 * (`agents/mcp_client.py`, `mcp_tools.py`, `code_mode/pattern.py`): a drawing in boxes of
 * page text, and the same steps as a table. Nothing in it is measured.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";

type Box = [string, string];
const LOOP: Box[] = [["The records", "(practice or this lab’s)"], ["MCP server", "tools/list, tools/call"], ["MCP client and host", "(this tab’s code)"],
  ["Request to the model", "tools in its tools field"], ["The model", "(Ollama on this computer)"]];
const CODE: Box[] = [["The records", "(practice or this lab’s)"], ["MCP server", "tools/list, tools/call"], ["The lab’s interpreter", "runs the program"],
  ["Request to the model", "typed interface in it"], ["The model", "writes one program"]];

/** One way as a row of boxes of page text (.ag-chain, drawn as the actor's loop is): the words wrap inside the boxes at any text size (lab-3w0). */
function Row({ id, boxes, back, label }: { id: string; boxes: Box[]; back: string; label: string }) {
  return <div className="ag-chain">
    <p className="ag-chain__label" id={id}>{label}</p>
    <ol className="ag-chain__stages" aria-labelledby={id}>
      {boxes.map(([one, two]) => <li key={one} className="ag-chain__stage">
        <strong className="ag-chain__title">{one}</strong>
        <span className="ag-chain__text">{two}</span>
      </li>)}
    </ol>
    <p className="ag-chain__back">{back}</p>
  </div>;
}

export function McpDiagram() {
  return <figure className="ag-figure">
    <figcaption><strong>Two ways to use the same tools</strong> (a drawing of what the lab’s code does, not measured data)</figcaption>
    <div className="ag-stack">
      <Row id="mcp-way-loop" boxes={LOOP} label="Tool calls: one round per request for tools"
        back="Then from the model back to the MCP client and host: the tool result goes into the next request." />
      <Row id="mcp-way-code" boxes={CODE} label="Code mode: one program makes the calls"
        back={"Then from the model back to the lab’s interpreter: it runs the program the model wrote, each tool call the program makes "
          + "goes through the host to the MCP server, and only what the program printed goes into the next request."} />
    </div>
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
