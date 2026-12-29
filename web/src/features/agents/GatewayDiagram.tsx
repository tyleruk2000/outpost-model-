/**
 * Every caller sends to one gateway, which logs, limits, looks in its cache and routes to
 * the models with time limits and a fallback: drawn from what the lab's gateway code does
 * (`server/modellab/agents/gateway/core.py` Gateway.handle, stages in order). A drawing
 * in boxes of page text and the same stages as a table. Nothing in it is measured.
 */
import { TableScroll } from "../../components/TableScroll";

const CALLERS = ["The help page", "The support tool", "The nightly script"];
const STAGES = ["1. Check and log", "2. Rate limit", "3. Cache", "4. Route, time limits", "5. Fallback"];
const MODELS: [string, string][] = [["First model", "tried first"], ["Fallback model", "tried if the first fails"]];

export function GatewayDiagram() {
  return <figure className="ag-figure">
    <figcaption><strong>Every model call through one place</strong> (a drawing of what the lab’s gateway code does, not measured data)</figcaption>
    {/* Boxes of page text (.ag-chain, drawn as the actor's loop is): the callers, the gateway and the models side by side where
        there is room, stacked otherwise, so the words wrap inside the boxes at any text size (lab-3w0). */}
    <div className="ag-chain ag-gw-chain">
      <ol className="ag-chain__stages" aria-label="Every model call through one place: the callers, the gateway’s stages in order, and the models">
        <li className="ag-chain__group">
          <ul className="ag-chain__boxes" aria-label="The callers">
            {CALLERS.map(name => <li key={name} className="ag-chain__box"><strong className="ag-chain__title">{name}</strong></li>)}
          </ul>
        </li>
        <li className="ag-chain__stage ag-chain__stage--gate">
          <strong className="ag-chain__title" id="ag-gw-gate">The gateway</strong>
          <ol className="ag-chain__steps" aria-labelledby="ag-gw-gate">
            {STAGES.map(stage => <li key={stage} className="ag-chain__text">{stage}
              {stage === "3. Cache" && <><br /><span className="ag-note">a hit goes straight back</span></>}</li>)}
          </ol>
        </li>
        <li className="ag-chain__group">
          <ul className="ag-chain__boxes" aria-label="The models">
            {MODELS.map(([name, note]) => <li key={name} className="ag-chain__box">
              <strong className="ag-chain__title">{name}</strong><span className="ag-chain__text">{note}</span></li>)}
          </ul>
          <p className="ag-chain__back">both in Ollama on this computer</p>
        </li>
      </ol>
    </div>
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
