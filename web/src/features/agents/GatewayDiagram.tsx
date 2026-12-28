/**
 * Every caller sends to one gateway, which logs, limits, looks in its cache and routes to
 * the models with time limits and a fallback: drawn from what the lab's gateway code does
 * (`server/modellab/agents/gateway/core.py` Gateway.handle, stages in order). A drawing
 * with a text alternative and the same stages as a table. Nothing in it is measured.
 */
import { TableScroll } from "../../components/TableScroll";

const CALLERS = ["The help page", "The support tool", "The nightly script"];
const STAGES = ["1. Check and log", "2. Rate limit", "3. Cache", "4. Route, time limits", "5. Fallback"];
const MODELS: [string, string][] = [["First model", "tried first"], ["Fallback model", "tried if the first fails"]];
const BOX_W = 150, BOX_H = 40, LEFT = 8, GATE_X = 210, GATE_W = 190, RIGHT_X = 460;

export function GatewayDiagram() {
  const width = RIGHT_X + BOX_W + 8;
  const height = 280;
  const gateTop = 24, gateHeight = 232;
  return <figure className="ag-figure">
    <figcaption><strong>Every model call through one place</strong> (a drawing of what the lab’s gateway code does, not measured data)</figcaption>
    {/* Wider than a phone: it scrolls in its own frame, which the keyboard reaches (and arrow keys scroll) while it overflows. */}
    <TableScroll label="The gateway drawing">
      <svg className="ag-gw-diagram" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
        aria-label={"Three callers, the help page, the support tool and the nightly script, each send their requests to one gateway instead of "
          + "to the models. Inside the gateway, in order: the request is checked and given a line in the log; the caller's bucket must hold a "
          + "permit; the cache is looked in, and a hit is answered from the kept reply without asking a model; a miss goes to the first model "
          + "with a time limit; if that attempt fails in a way another model could help with, the fallback model is tried in the time left."}>
        <g aria-hidden="true">
          {CALLERS.map((name, i) => {
            const y = gateTop + 20 + i * 72;
            return <g key={name}>
              <rect className="ag-node__box" x={LEFT} y={y} width={BOX_W} height={BOX_H} rx={4} />
              <text className="ag-node__label" x={LEFT + 10} y={y + 25}>{name}</text>
              <line className="ag-diagram__edge ag-diagram__edge--taken" x1={LEFT + BOX_W} y1={y + BOX_H / 2} x2={GATE_X} y2={y + BOX_H / 2} />
            </g>;
          })}
          <rect className="ag-node__box ag-gw-diagram__gate" x={GATE_X} y={gateTop} width={GATE_W} height={gateHeight} rx={6} />
          <text className="ag-node__state" x={GATE_X + 10} y={gateTop - 8}>The gateway</text>
          {STAGES.map((stage, i) => <text key={stage} className="ag-node__label" x={GATE_X + 12} y={gateTop + 34 + i * 44}>{stage}</text>)}
          <text className="ag-diagram__note" x={GATE_X + 12} y={gateTop + 34 + 2 * 44 + 16}>a hit goes straight back</text>
          {MODELS.map(([name, note], i) => {
            const y = gateTop + 60 + i * 96;
            return <g key={name}>
              <line className="ag-diagram__edge ag-diagram__edge--taken" x1={GATE_X + GATE_W} y1={y + BOX_H / 2} x2={RIGHT_X} y2={y + BOX_H / 2} />
              <rect className="ag-node__box" x={RIGHT_X} y={y} width={BOX_W} height={BOX_H + 12} rx={4} />
              <text className="ag-node__label" x={RIGHT_X + 10} y={y + 22}>{name}</text>
              <text className="ag-diagram__note" x={RIGHT_X + 10} y={y + 40}>{note}</text>
            </g>;
          })}
          <text className="ag-diagram__note" x={RIGHT_X} y={gateTop + 236}>both in Ollama on this computer</text>
        </g>
      </svg>
    </TableScroll>
    <TableScroll label="The gateway's stages, step by step">
      <table className="data-table teaching-table ag-table">
        <caption>The same drawing as a table</caption>
        <thead><tr><th scope="col">Stage</th><th scope="col">What the lab’s gateway does</th><th scope="col">What the caller gets if it stops here</th></tr></thead>
        <tbody>
          <tr><th scope="row">1. Check and log</th><td>Gives the request an id and starts its line in the request log, checks the body against the fields it accepts and works out its cache key.</td>
            <td>A refusal naming the field (422), before any model is asked.</td></tr>
          <tr><th scope="row">2. Rate limit</th><td>Takes one permit from the caller’s bucket. A hit takes one too: the limit is on how often a caller asks.</td>
            <td>429 at once, with Retry-After: the seconds until the next permit.</td></tr>
          <tr><th scope="row">3. Cache</th><td>Looks for a kept reply under the request’s cache key, worked out at the check from everything that can change the reply.</td>
            <td>A hit: the kept reply’s bytes, with no request to a model.</td></tr>
          <tr><th scope="row">4. Route, time limits</th><td>A miss goes to the first model, the attempt given the smaller of its attempt limit and what is left of the overall limit.</td>
            <td>The model’s reply, kept in the cache for its time to live.</td></tr>
          <tr><th scope="row">5. Fallback</th><td>If the first attempt timed out, Ollama did not answer, or Ollama failed (5xx), the fallback model is tried in the time left.</td>
            <td>The fallback’s reply, or 502 or 504 when no model answered in time.</td></tr>
        </tbody>
      </table>
    </TableScroll>
  </figure>;
}
