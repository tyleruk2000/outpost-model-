/**
 * Try it from a terminal: the front door's address, a curl command that sends the worked
 * example as caller my-script, what each reply header means, and who can reach the door
 * (`server/modellab/agents/gateway/routes.py` chat). The page shows the command; it runs
 * nothing.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import type { GatewayOverview } from "./gatewayApi";

const HEADER_WORDS: Record<string, string> = {
  "x-gateway-request": "The request’s id: its line in the request log.",
  "x-gateway-cache": "hit (answered from a kept reply), miss (sent to a model), off (not looked up: the cache is off or damaged, or the request ended before the cache) or skip (bypassed for this request).",
  "x-gateway-model": "The model that answered, when one did: the first model, or the fallback.",
  "x-gateway-attempts": "How many attempts the gateway recorded for this one: 0 for a hit or a refusal, 2 after a fallback. An attempt the lab refused itself, before sending it, counts too.",
  "x-gateway-ms": "The time from the gateway receiving the request to its answer being ready, in milliseconds, measured in the lab’s server.",
  "x-gateway-log": "not-kept when the gateway could not write the request’s line in its log; absent otherwise.",
  "Retry-After": "On a 429 refusal: the whole seconds until this caller’s bucket holds a permit again.",
};

const quoted = (text: string) => `'${text.replaceAll("'", `'\\''`)}'`;

/** The command, for the lab at `origin`. */
export function curlCommand(origin: string, gateway: GatewayOverview): string {
  const body = { ...gateway.example.body, model: gateway.settings.route?.first.name ?? gateway.example.body.model };
  return [
    "curl -sS -D - -w '\\n%{time_total} s in all, timed by curl\\n' \\",
    "  -H 'content-type: application/json' \\",
    `  -H '${gateway.front_door.caller_header}: my-script' \\`,
    `  --data-binary ${quoted(JSON.stringify(body))} \\`,
    `  ${origin}${gateway.front_door.path}`,
  ].join("\n");
}

export function GatewayTerminal({ gateway, origin }: { gateway: GatewayOverview; origin: string }) {
  const door = gateway.front_door;
  return <div className="ag-stack">
    <p>The gateway is not only this page’s: any program on this computer can send an Ollama chat request to its front door, <code>{origin}{door.path}</code>, and get
      Ollama’s reply back with the gateway’s headers. Every request on this page, and every request sent there, goes through the same code.</p>
    <details className="ag-block"><summary>The curl command</summary>
      <p className="ag-note">It sends the worked example as caller my-script, so it uses that caller’s own bucket, not the page’s, and shares the
        page’s cache: the caller is not part of the cache key. <code>-D -</code> prints the reply’s headers; <code>-w</code> prints the time curl
        measured. The front door takes <code>content-type: application/json</code> only (415 otherwise). The names{" "}
        {door.reserved_callers.join(", ")} are kept for the lab’s page and experiments and are refused from here. Add{" "}
        <code>-H &apos;{door.cache_header}: skip&apos;</code> to bypass the cache for one request.</p>
      <pre className="ag-pre" tabIndex={0} aria-label="The curl command">{curlCommand(origin, gateway)}</pre>
    </details>
    <h3>What the reply’s headers mean</h3>
    <dl className="ag-defs">
      {door.reply_headers.map(h => <div key={h}><dt><code>{h}</code></dt><dd>{HEADER_WORDS[h] ?? "Set by the gateway."}</dd></div>)}
    </dl>
    <h3>Who can reach the front door</h3>
    <p>This computer only. Every gateway route, this page’s included, refuses a request from another computer with the code{" "}
      <code>gateway_this_computer_only</code>, whether or not the lab listens on the network and whether or not it sends the{" "}
      <GlossaryTerm term="Access token">access token</GlossaryTerm>. The lab tells this computer apart by the address the connection comes from, not
      by anything the sender says. The rest of the lab is reachable from the network as before; the gateway is not, by the owner’s choice. So a
      browser on another computer sees this tab refused, and in a container a request the lab sees arrive from outside the container is refused
      too. The host and origin checks still apply: a web page on another site cannot
      send to it.</p>
  </div>;
}
