/**
 * The gateway's request log: one line per request it received, newest first, 50 at a
 * time, filtered by caller and outcome on the server; each row opens its details and, while
 * kept, the exact bytes of each attempt. "Delete the gateway's records" goes through the
 * lab's deletion kind `agent-gateway`. Every read here is a GET of files; nothing is sent
 * to Ollama.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatBytes, formatCount, formatNumber } from "../../components/format";
import { gatewayKey, type GatewayOverview, type LogLine, useAttemptBytes, useGatewayLog, useGatewayRequest } from "./gatewayApi";
import { AttemptsTable, GatewayRequestFlow } from "./GatewaySend";
import { CACHE_WORDS, fromWords, OUTCOME_WORDS, senderWords } from "./gatewayWords";

const ms = (value: number | null | undefined) => value == null ? "—" : `${formatNumber(value, { digits: 1 })} ms`;
const when = (iso: string) => new Date(iso).toLocaleString("en-GB", { timeZone: "UTC", hour12: false }) + " UTC";

/** What is damaged, in words, from the overview; empty when nothing is. */
export function damageWords(gateway: GatewayOverview): string[] {
  const d = gateway.damage;
  const out: string[] = [];
  if (d.settings) out.push(`Settings: ${d.settings}`);
  if (d.log) out.push(`Request log: ${d.log}`);
  if (d.log_unreadable_lines) out.push(`Request log: ${formatCount(d.log_unreadable_lines)} ${d.log_unreadable_lines === 1 ? "line" : "lines"} could not be read and ${d.log_unreadable_lines === 1 ? "is" : "are"} left out`);
  if (d.bodies) out.push(`Kept bytes: ${d.bodies}`);
  if (d.cache) out.push(`Cache: ${d.cache}`);
  return out;
}

function KeptBytes({ id, n, side }: { id: string; n: number; side: "request" | "response" }) {
  const [open, setOpen] = useState(false);
  const bytes = useAttemptBytes(id, n, side, open);
  const what = side === "request" ? `the bytes attempt ${n} sent to Ollama` : `the bytes attempt ${n} received`;
  return <div className="ag-stack">
    <button type="button" className="button button--small" data-no-explain="view" aria-expanded={open} onClick={() => setOpen(o => !o)}>
      {open ? `Hide ${what}` : `Show ${what}`}</button>
    {open && (bytes.isPending ? <Loading label="Reading the kept bytes" /> : bytes.isError ? <ErrorState error={bytes.error} retry={() => void bytes.refetch()} />
      : <pre className="ag-pre ag-pre--short mcp-bytes" tabIndex={0} aria-label={`Attempt ${n} of ${id}, ${side === "request" ? "request" : "reply"}, exact bytes`}>{bytes.data}</pre>)}
  </div>;
}

function LineDetails({ line }: { line: LogLine }) {
  const one = useGatewayRequest(line.id, true);
  return <div className="ag-stack ag-gw-details">
    <GatewayRequestFlow line={line} where="log" />
    <dl className="ag-defs ag-gw-facts">
      <div><dt>Cache key</dt><dd><code className="mcp-bytes">{line.key ?? "None: refused before it was worked out"}</code></dd></div>
      <div><dt>Model asked</dt><dd>{line.model_asked ?? "—"}</dd></div>
      <div><dt>Error code</dt><dd>{line.error ?? "None"}</dd></div>
      <div><dt>Permits</dt><dd>{line.bucket ? `${formatNumber(line.bucket.before, { digits: 2 })} before, ${formatNumber(line.bucket.after, { digits: 2 })} after (holds ${line.bucket.capacity})` : "None taken"}</dd></div>
      {line.retry_after != null && <div><dt>Retry-After</dt><dd>{line.retry_after} s</dd></div>}
      <div><dt>Check and key, lookup</dt><dd>{ms(line.check_ms)}, {ms(line.lookup_ms)}</dd></div>
      <div><dt>Code check</dt><dd>{line.check ? `${line.check.passed ? "Passed" : "Failed"} (the reply must contain ${line.check.rule.number})` : "Not checked"}</dd></div>
      <div><dt>Other work with Ollama when it started</dt><dd>{line.other_ollama_work ? "Yes: an agents run or another gateway attempt was in flight, so its time may include waiting" : "None"}</dd></div>
    </dl>
    <AttemptsTable line={line} />
    {line.attempts.length > 0 && (one.isPending ? <Loading label="Reading which bytes are kept" />
      : one.isError ? <ErrorState error={one.error} retry={() => void one.refetch()} />
        : line.attempts.map(a => {
          const kept = one.data.kept[String(a.n)];
          if (!kept) return null;
          return <div key={a.n} className="ag-stack">
            {kept.request ? <KeptBytes id={line.id} n={a.n} side="request" /> : <p className="ag-note">Attempt {a.n}: the bytes sent are no longer kept (only the newest requests’ are); their SHA-256 is {a.request_sha256 ?? "not recorded"}.</p>}
            {kept.response ? <KeptBytes id={line.id} n={a.n} side="response" /> : <p className="ag-note">Attempt {a.n}: the reply’s bytes are no longer kept; their SHA-256 is {a.response_sha256 ?? "not recorded"}.</p>}
          </div>;
        }))}
  </div>;
}

function DeleteRecords({ gateway }: { gateway: GatewayOverview }) {
  const client = useQueryClient();
  const routes = serverDeletion("agent-gateway", "records");
  const unavailable = gateway.experiment ? "An experiment is running: stop it or wait for it first." : gateway.busy ? "A request is being answered: try again in a moment." : null;
  return <ConfirmDeletion label="Delete the gateway’s records" title="Delete the gateway’s records?" level={3} load={routes.load} confirm={routes.confirm}
    unavailable={unavailable}
    describe={() => <p>The request log, the kept bytes, the cache and the experiments’ records go, damaged files included. While they go the gateway
      answers every request with 503 and writes nothing.</p>}
    keeps={<p>The gateway’s settings are kept, and so are the agents lab’s runs and the models in Ollama.</p>}
    onDeleted={() => {
      void client.invalidateQueries({ queryKey: gatewayKey });
      void client.invalidateQueries({ queryKey: ["storage"] });
    }} />;
}

export function GatewayLog({ gateway, sentHere }: { gateway: GatewayOverview; sentHere: ReadonlySet<string> }) {
  const [caller, setCaller] = useState("");
  const [outcome, setOutcome] = useState("");
  const [opened, setOpened] = useState<string | null>(null);
  const log = useGatewayLog(caller, outcome);
  const rows = log.data?.pages.flatMap(p => p.requests) ?? [];
  const callers = [...new Set(["page", ...gateway.buckets.map(b => b.caller), ...rows.map(r => r.caller).filter((c): c is string => !!c), ...(caller ? [caller] : [])])].sort();
  const filtered = !!caller || !!outcome;
  const damage = damageWords(gateway);
  const openedLine = rows.find(r => r.id === opened) ?? null;
  const networkPage = rows.some(r => r.caller === "page" && r.from === "network" && !sentHere.has(r.id));

  return <div className="ag-stack">
    <p>The gateway writes one line for every request it received, whatever happened to it: who sent it, where from, what the cache and the bucket did,
      and every attempt’s times and Ollama’s counts. A line never holds the question or the reply; the exact bytes of the newest{" "}
      {formatCount(gateway.limits.kept_bodies)} requests’ attempts are kept beside it. The log keeps at most {formatCount(gateway.limits.log_lines)} lines
      ({formatCount(gateway.log.lines)} now{gateway.storage.bytes != null ? `; the gateway’s files take ${formatBytes(gateway.storage.bytes)}` : ""}).</p>
    <p className="ag-note">Each line says where its request came from, read from the connection: <strong>this computer</strong> or <strong>network</strong>.
      The caller’s name is whatever the sender says. The lab’s own page is caller page; a program can send the page’s header too and be page. So only a
      request this tab sent since it was opened is marked as sent from this tab: the tab keeps their ids in its memory, and a reload forgets them.</p>
    {networkPage && <p className="note">Some lines with caller page came from the network and are not among this tab’s sends since it was opened. They may
      be this page open in a browser on a computer other than the lab’s, or a program on the network sending the page’s header: the gateway cannot tell them apart.</p>}
    {damage.length > 0 && <div className="note" role="note">
      <p><strong>Part of the gateway’s records is damaged.</strong> Requests are still answered; the rest is shown. Delete the gateway’s records (below) clears it.</p>
      <ul className="ag-list">{damage.map(d => <li key={d}>{d}</li>)}</ul>
    </div>}
    <div className="ag-fields">
      <Explained id="agents.gateway.log_caller">
        {control => <label className="field"><span className="field__label">Caller</span>
          <select {...control} value={caller} onChange={event => { setCaller(event.target.value); setOpened(null); }}>
            <option value="">Every caller</option>
            {callers.map(c => <option key={c} value={c}>{c}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.log_outcome">
        {control => <label className="field"><span className="field__label">Outcome</span>
          <select {...control} value={outcome} onChange={event => { setOutcome(event.target.value); setOpened(null); }}>
            <option value="">Every outcome</option>
            {gateway.outcomes.map(o => <option key={o} value={o}>{OUTCOME_WORDS[o]}</option>)}
          </select></label>}
      </Explained>
    </div>
    {log.isPending ? <Loading label="Reading the gateway’s request log" />
      : log.isError ? <ErrorState error={log.error} retry={() => void log.refetch()} />
        : !rows.length ? (filtered ? <Empty title="No request matches these filters" hint="Choose Every caller and Every outcome to see the whole log." />
          : <Empty title="No requests yet: send one" hint="Send one request above, or from a terminal with the curl command below. Each appears here as one line." />)
          : <TableScroll label="The gateway's request log">
            <table className="data-table teaching-table ag-table ag-gw-log">
              <caption>The request log, newest first{filtered ? " (filtered)" : ""}: {formatCount(rows.length)} shown</caption>
              <thead><tr><th scope="col">Request</th><th scope="col">When</th><th scope="col">Caller</th><th scope="col">From</th><th scope="col">Who sent it</th>
                <th scope="col">Outcome</th><th scope="col">Status</th><th scope="col">Cache</th><th scope="col">Model that answered</th>
                <th scope="col">In the gateway</th><th scope="col">Details</th></tr></thead>
              <tbody>{rows.map(r => {
                const open = opened === r.id;
                return <tr key={r.id} aria-selected={open}>
                  <th scope="row">{r.id}</th><td>{when(r.at)}</td><td>{r.caller ?? "—"}</td><td>{fromWords(r.from)}</td>
                  <td>{senderWords(r, sentHere)}</td><td>{OUTCOME_WORDS[r.outcome]}</td><td className="data-table__num">{r.status}</td>
                  <td>{r.cache ? CACHE_WORDS[r.cache] : "—"}</td><td>{r.model_answered ?? "—"}</td><td className="data-table__num">{ms(r.gateway_ms)}</td>
                  <td><button type="button" className="button button--small" data-no-explain="disclosure" aria-expanded={open}
                    aria-controls={`ag-gw-line-${r.id}`} onClick={() => setOpened(open ? null : r.id)}>{open ? `Hide ${r.id}` : `Details of ${r.id}`}</button></td>
                </tr>;
              })}</tbody>
            </table>
          </TableScroll>}
    {/* Outside the table's sideways-scrolling box, so the flow is drawn at the page's width, not the table's. */}
    {openedLine && <section className="ag-block" id={`ag-gw-line-${openedLine.id}`} aria-labelledby={`ag-gw-line-${openedLine.id}-title`}>
      <h3 id={`ag-gw-line-${openedLine.id}-title`}>Details of request {openedLine.id}</h3>
      <LineDetails line={openedLine} />
    </section>}
    {log.hasNextPage && <button type="button" className="button" data-no-explain="paging" disabled={log.isFetchingNextPage}
      onClick={() => void log.fetchNextPage()}>Show older requests</button>}
    {log.isFetchingNextPage && <Loading label="Reading older requests" />}
    <h3>Delete the gateway’s records</h3>
    <DeleteRecords gateway={gateway} />
  </div>;
}
