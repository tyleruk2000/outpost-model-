/**
 * One request through the gateway: the worked example's body (question, seed and the most
 * tokens to write editable, the rest read only), three Send buttons, the result card with
 * each stage and attempt on a time axis, and a table of every send from this tab.
 *
 * Each Send is one `POST /api/gateway/chat` as caller page; it contacts Ollama only on a
 * miss. The result's line is then read from the log (`GET /api/gateway/requests/{id}`).
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatBytes, formatCount, formatDuration, formatNumber } from "../../components/format";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import { type Attempt, type ExampleBody, type Exchange, gatewayBase, gatewayKey, type GatewayOverview, gatewayRequestKey, type LogLine,
  type OneRequest, sendThroughGateway } from "./gatewayApi";
import { gatewayFlow } from "./gatewayFlow";
import { ATTEMPT_WORDS, CACHE_WORDS, errorOf, OUTCOME_WORDS, replyText } from "./gatewayWords";

export type SendKind = "example" | "again" | "space";
export const SEND_WORDS: Record<SendKind, string> = { example: "The request as set above", again: "The same again", space: "One space added" };

export interface Sent { n: number; kind: SendKind; body: ExampleBody; exchange: Exchange; line: LogLine | null; lineError: unknown }

const MAX_SEED = 2 ** 31 - 1;
const ms = (value: number | null | undefined) => value == null ? "—" : `${formatNumber(value, { digits: 1 })} ms`;
const whole = (text: string, low: number, high: number, fallback: number) => {
  const n = Math.trunc(Number(text));
  return Number.isFinite(n) && text.trim() !== "" ? Math.max(low, Math.min(high, n)) : fallback;
};

/** The body the page sends: the worked example's, to the route's first model, with the person's fields; a seed of null leaves the seed out. */
export function bodyFor(example: ExampleBody, model: string, question: string, seed: number | null, numPredict: number): ExampleBody {
  const { seed: _seed, ...options } = example.options;
  return { ...example, model, messages: example.messages.map(m => m.role === "user" ? { ...m, content: question } : m),
    options: seed == null ? { ...options, num_predict: numPredict } : { ...options, seed, num_predict: numPredict } };
}

const userOf = (body: ExampleBody) => body.messages.find(m => m.role === "user")?.content ?? "";
const withSpace = (body: ExampleBody): ExampleBody => ({ ...body, messages: body.messages.map(m => m.role === "user" ? { ...m, content: `${m.content} ` } : m) });

/** The outcome in words: the log line's when it was kept, otherwise what the status and error say. */
export function outcomeOf(sent: Sent): string {
  if (sent.line) return OUTCOME_WORDS[sent.line.outcome];
  const error = errorOf(sent.exchange.text);
  if (sent.exchange.status === 200) return "Answered (its line was not kept)";
  return error ? `Refused: ${error.code}` : `HTTP ${sent.exchange.status}`;
}

/** The stages and attempts of one request on one time axis, from its log line; the attempts table is its twin. */
function AttemptBars({ line }: { line: LogLine }) {
  const end = Math.max(line.gateway_ms, ...line.attempts.map(a => a.ended_ms), 0.001);
  const pct = (value: number) => `${Math.max(0, Math.min(100, (value / end) * 100))}%`;
  const rows: { label: string; from: number; to: number; tone: string }[] = [];
  if (line.check_ms != null) rows.push({ label: `Check and key: ${ms(line.check_ms)}`, from: 0, to: line.check_ms, tone: "check" });
  if (line.lookup_ms != null) rows.push({ label: `Cache lookup: ${ms(line.lookup_ms)}`, from: line.check_ms ?? 0, to: (line.check_ms ?? 0) + line.lookup_ms, tone: "cache" });
  for (const a of line.attempts) rows.push({ label: `Attempt ${a.n}, ${a.model}: ${ATTEMPT_WORDS[a.ended].toLowerCase()}, ${ms(a.ended_ms - a.started_ms)}`,
    from: a.started_ms, to: a.ended_ms, tone: a.ended === "ok" ? "ok" : "failed" });
  return <figure className="ag-figure">
    <figcaption><strong>Where the time went</strong> (measured in the lab’s server, from the request’s line; 0 to {ms(end)})</figcaption>
    <ol className="ag-gw-bars" aria-label={`Stages of request ${line.id} on a time axis`}>
      {rows.map(row => <li key={row.label} className="ag-gw-bars__row">
        <span className="ag-gw-bars__label">{row.label}</span>
        <span className="ag-gw-bars__track" aria-hidden="true">
          <span className={`ag-gw-bars__bar ag-gw-bars__bar--${row.tone}`} style={{ insetInlineStart: pct(row.from), inlineSize: `max(2px, ${pct(row.to - row.from)})` }} />
        </span>
      </li>)}
      <li className="ag-gw-bars__row"><span className="ag-gw-bars__label">The whole request in the gateway: {ms(line.gateway_ms)}</span>
        <span className="ag-gw-bars__track" aria-hidden="true"><span className="ag-gw-bars__bar ag-gw-bars__bar--whole" style={{ insetInlineStart: 0, inlineSize: pct(line.gateway_ms) }} /></span></li>
    </ol>
  </figure>;
}

/** Each attempt: what Ollama reported, and the time outside the model worked out from two measured values. */
export function AttemptsTable({ line }: { line: LogLine }) {
  if (!line.attempts.length) return <p className="ag-note">No attempt was made: {line.cache === "hit" ? "the reply came from the cache, and no model was asked." : "the request ended before any model was asked."}</p>;
  const outside = (a: Attempt) => {
    const total = a.timings_ns?.total_duration;
    if (a.wall_ms == null || total == null) return "—";
    const left = a.wall_ms - total / 1e6;
    return left < 0 ? "Not worked out: Ollama reported more time than the attempt took" : ms(left);
  };
  return <TableScroll label={`Attempts of request ${line.id}`}>
    <table className="data-table teaching-table ag-table">
      <caption>Attempts of request {line.id}: times measured by the gateway, counts and durations reported by Ollama</caption>
      <thead><tr><th scope="col">Attempt</th><th scope="col">Model</th><th scope="col">Limit</th><th scope="col">Started</th><th scope="col">Ended</th>
        <th scope="col">How it ended</th><th scope="col">Tokens read (from Ollama’s cache)</th><th scope="col">Tokens written</th>
        <th scope="col">Ollama’s total</th><th scope="col">Load, prompt, writing</th><th scope="col">Outside the model (worked out)</th></tr></thead>
      <tbody>{line.attempts.map(a => <tr key={a.n}>
        <th scope="row">{a.n}</th><td>{a.model}</td><td className="data-table__num">{formatNumber(a.limit_s, { digits: 1 })} s</td>
        <td className="data-table__num">{ms(a.started_ms)}</td><td className="data-table__num">{ms(a.ended_ms)}</td>
        <td>{ATTEMPT_WORDS[a.ended]}{a.status != null ? ` (HTTP ${a.status})` : ""}</td>
        <td className="data-table__num">{a.usage?.prompt_eval_count == null ? "Not reported" : `${formatCount(a.usage.prompt_eval_count)} (${formatCount(a.usage.prompt_eval_cached_count ?? 0)})`}</td>
        <td className="data-table__num">{a.usage?.eval_count == null ? "Not reported" : formatCount(a.usage.eval_count)}</td>
        <td className="data-table__num">{a.timings_ns?.total_duration == null ? "Not reported" : formatDuration(a.timings_ns.total_duration, "ns", { as: "ms", digits: 1 })}</td>
        <td>{a.timings_ns ? ["load_duration", "prompt_eval_duration", "eval_duration"].map(k => {
          const v = a.timings_ns![k as keyof NonNullable<Attempt["timings_ns"]>];
          return v == null ? "—" : formatDuration(v, "ns", { as: "ms", digits: 1 });
        }).join(", ") : "Not reported"}</td>
        <td>{outside(a)}</td>
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

/** Where the rest of a box's figures are on the tab: the flow carries one per box, the step's time. */
function whereItsFiguresAre(node: FlowNode, where: "send" | "log"): string | null {
  if (node.kind === "model") return node.state === "not_reached" ? null : "Ollama’s counts and the bytes are in the attempts table below.";
  if (node.id === "check" || node.id === "cache") return where === "send" ? "Where the time went, below, draws this time on one axis with the others." : "The same time is under Check and key, lookup, below.";
  if (node.id === "limit") return where === "send" ? "The permits before and after are under Caller page’s permits, above." : "The permits before and after are under Permits, below.";
  return null;
}

/**
 * The steps one request went through, from its log line: which way it went, in boxes (the
 * gateway's order in `core.py`), each with its own time; the time bars and the attempts table
 * beside it give the rest.
 */
export function GatewayRequestFlow({ line, where }: { line: LogLine; where: "send" | "log" }) {
  const record = useMemo(() => gatewayFlow(line, { figures: "time" }), [line]);
  return <ProcessFlow label={`The steps request ${line.id} went through`} record={record}
    detail={node => { const words = whereItsFiguresAre(node, where); return words ? <p className="ag-note">{words}</p> : null; }} />;
}

function SentCard({ sent, example }: { sent: Sent; example: GatewayOverview["example"] }) {
  const { exchange, line } = sent;
  const h = exchange.headers;
  const error = exchange.status === 200 ? null : errorOf(exchange.text);
  const text = exchange.status === 200 ? replyText(exchange.text) : null;
  const id = h["x-gateway-request"];
  // The Send buttons are disabled while the request is out, which drops their focus: the new result's heading takes it.
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, []);
  return <article className="ag-block ag-gw-card" aria-labelledby={`ag-gw-sent-${sent.n}`}>
    <h3 ref={heading} id={`ag-gw-sent-${sent.n}`} tabIndex={-1}>Send {sent.n}{id ? `, request ${id}` : ""}: HTTP {exchange.status}, {outcomeOf(sent).toLowerCase()}</h3>
    <dl className="ag-defs ag-gw-facts">
      <div><dt>What was sent</dt><dd>{SEND_WORDS[sent.kind]}: {formatBytes(exchange.sentBytes)} of JSON to <code>{gatewayBase}/chat</code> as caller page</dd></div>
      <div><dt>Cache (<code>x-gateway-cache</code>)</dt><dd>{h["x-gateway-cache"] ? `${h["x-gateway-cache"]}: ${CACHE_WORDS[h["x-gateway-cache"] as keyof typeof CACHE_WORDS] ?? ""}` : "Not given"}</dd></div>
      <div><dt>Model that answered (<code>x-gateway-model</code>)</dt><dd>{h["x-gateway-model"] ?? "None"}</dd></div>
      <div><dt>Attempts (<code>x-gateway-attempts</code>)</dt><dd>{h["x-gateway-attempts"] ?? "Not given"}</dd></div>
      <div><dt>Time in the gateway (<code>x-gateway-ms</code>, measured in the lab’s server)</dt><dd>{h["x-gateway-ms"] ? `${h["x-gateway-ms"]} ms` : "Not given"}</dd></div>
      <div><dt>Time in this browser (measured by this browser, not saved)</dt><dd>{ms(exchange.browserMs)}</dd></div>
      {h["retry-after"] && <div><dt>Retry-After</dt><dd>{h["retry-after"]} s until this caller’s next permit</dd></div>}
      {line?.bucket && <div><dt>Caller page’s permits</dt><dd>{formatNumber(line.bucket.before, { digits: 2 })} before, {formatNumber(line.bucket.after, { digits: 2 })} after (holds {line.bucket.capacity}, one added every {line.bucket.refill_seconds} s)</dd></div>}
    </dl>
    {h["x-gateway-log"] === "not-kept" && <p className="note">This request’s line was not kept: the gateway could not write its log. The request was still answered.</p>}
    {error && <ErrorState error={new ApiError({ status: exchange.status, code: error.code, message: error.message, hint: error.hint })} />}
    {text != null && <>
      <p className="ag-note">The reply’s text, from the bytes the gateway returned:</p>
      <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Reply text of send ${sent.n}`}>{text}</pre>
      {h["x-gateway-cache"] === "hit" && <p className="ag-note">A hit returns the first reply again, byte for byte. No model was asked, so nothing was
        spent on it; but a model sampling at random might have written another reply.</p>}
      {line && <p>{line.check ? <>Code check, by the lab’s code (the reply must contain the number {line.check.rule.number}, commas ignored; a reply
        listing several numbers passes if one is right): <strong>{line.check.passed ? "passed" : "failed"}</strong>.</>
        : `Not checked: only the worked example’s question has a known answer (${example.check.number}), so the lab checks only that question.`}</p>}
    </>}
    {line ? <><GatewayRequestFlow line={line} where="send" /><AttemptBars line={line} /><AttemptsTable line={line} /></>
      : sent.lineError ? <ErrorState error={sent.lineError} /> : null}
  </article>;
}

export function GatewaySend({ gateway, sends, onSent }: { gateway: GatewayOverview; sends: Sent[]; onSent: (sent: Sent) => void }) {
  const client = useQueryClient();
  const example = gateway.example.body;
  const [question, setQuestion] = useState(userOf(example));
  const [seed, setSeed] = useState(String(example.options.seed));
  const [predict, setPredict] = useState(String(example.options.num_predict));
  const [noSeed, setNoSeed] = useState(false);
  const route = gateway.settings.route;
  const model = route?.first.name ?? example.model;
  const body = bodyFor(example, model, question, noSeed ? null : whole(seed, 0, MAX_SEED, example.options.seed ?? 1), whole(predict, 1, gateway.limits.num_predict, example.options.num_predict));
  const last = sends.at(-1);
  const send = useMutation({
    mutationFn: async ({ kind, value }: { kind: SendKind; value: ExampleBody }): Promise<Sent> => {
      const text = kind === "again" && last ? last.exchange.sentText : JSON.stringify(value);
      const exchange = await sendThroughGateway(text);
      const id = exchange.headers["x-gateway-request"];
      let line: LogLine | null = null, lineError: unknown = null;
      if (id && exchange.headers["x-gateway-log"] !== "not-kept" && exchange.status !== 503) {
        try {
          line = (await client.fetchQuery({ queryKey: gatewayRequestKey(id), staleTime: 0,
            queryFn: ({ signal }) => api.get<OneRequest>(`${gatewayBase}/requests/${encodeURIComponent(id)}`, { signal }) })).request;
        } catch (caught) { lineError = caught; }
      }
      return { n: sends.length + 1, kind, body: value, exchange, line, lineError };
    },
    onSuccess: sent => { onSent(sent); void client.invalidateQueries({ queryKey: gatewayKey }); },
  });
  const blocked = !route ? "Save a first model in the gateway’s settings (above) first: with no route the gateway refuses every request." : null;
  const disabled = !!blocked || send.isPending;
  const go = (kind: SendKind) => {
    const value = kind === "example" ? body : kind === "again" ? last!.body : withSpace(last!.body);
    send.mutate({ kind, value });
  };
  const announce = send.isPending ? "Sending through the gateway." : last ? `Send ${last.n}: HTTP ${last.exchange.status}, ${outcomeOf(last).toLowerCase()}.` : "";

  return <div className="ag-stack">
    <p>The worked example: a community garden’s helper asks the model how much water Greenhouse A needs. Its answer should contain 24, which the lab’s
      code checks. Press <strong>Send through the gateway</strong> once (a <GlossaryTerm term="Cache hit and miss">miss</GlossaryTerm>: a model is asked),
      then <strong>Send the same again</strong> (a hit: the kept reply comes back without asking a model), then <strong>Send with one space added</strong>:
      one space makes a different <GlossaryTerm term="Cache key">cache key</GlossaryTerm>, so it is a miss again. Every press that passes the gateway’s check takes one
      permit from caller page’s bucket, a hit included.</p>
    <div className="ag-fields">
      <Explained id="agents.gateway.question">
        {control => <label className="field ag-gw-question"><span className="field__label">Question</span>
          <textarea {...control} rows={3} maxLength={gateway.limits.content_characters} value={question} disabled={send.isPending}
            onChange={event => setQuestion(event.target.value)} /></label>}
      </Explained>
      <Explained id="agents.gateway.seed">
        {control => <label className="field"><span className="field__label">Seed</span>
          <input {...control} type="number" min={0} max={MAX_SEED} step={1} value={seed} disabled={send.isPending || noSeed} onChange={event => setSeed(event.target.value)} /></label>}
      </Explained>
      <Explained id="agents.gateway.no_seed">
        {control => <label className="field field--check"><input {...control} type="checkbox" checked={noSeed} disabled={send.isPending}
          onChange={event => setNoSeed(event.target.checked)} /><span className="field__label">Send with no seed</span></label>}
      </Explained>
      <Explained id="agents.gateway.num_predict">
        {control => <label className="field"><span className="field__label">Most tokens to write</span>
          <input {...control} type="number" min={1} max={gateway.limits.num_predict} step={1} value={predict} disabled={send.isPending}
            onChange={event => setPredict(event.target.value)} /></label>}
      </Explained>
    </div>
    <details className="ag-block"><summary>The whole body that Send through the gateway sends</summary>
      <p className="ag-note">The rest of the body is the worked example’s and cannot be changed here. The model is the route’s first model.</p>
      <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="The body to send">{JSON.stringify(body, null, 2)}</pre>
    </details>
    <p className="ag-note" id="ag-gw-send-sends">Each press sends one request to the lab’s gateway as caller page. On a miss the gateway sends it to
      {" "}{model}{route?.fallback ? ` (and, if that attempt fails, to ${route.fallback.name})` : ""} in Ollama on this computer; on a hit or a refusal no model is asked.</p>
    <div className="ag-choices">
      <Explained action="agents.gateway.send">
        {control => <button {...control} type="button" className="button button--primary" disabled={disabled || !question.trim()}
          aria-describedby={`ag-gw-send-sends ${control["aria-describedby"] ?? ""}`.trim()} onClick={() => go("example")}>Send through the gateway</button>}
      </Explained>
      <Explained action="agents.gateway.send_again">
        {control => <button {...control} type="button" className="button" disabled={disabled || !last} onClick={() => go("again")}>Send the same again</button>}
      </Explained>
      <Explained action="agents.gateway.send_space">
        {control => <button {...control} type="button" className="button" disabled={disabled || !last} onClick={() => go("space")}>Send with one space added</button>}
      </Explained>
    </div>
    {blocked && <p className="note">{blocked}</p>}
    <p className="visually-hidden" role="status" aria-live="polite">{announce}</p>
    {send.isPending && <Loading label="Waiting for the gateway’s answer" />}
    {send.isError && <ErrorState error={send.error} />}
    {last ? <SentCard key={last.n} sent={last} example={gateway.example} />
      : <Empty title="Nothing sent from this tab yet" hint="Press Send through the gateway. The result, each stage’s time and the model’s reply appear here." />}
    {sends.length > 0 && <TableScroll label="Every send from this tab">
      <table className="data-table teaching-table ag-table">
        <caption>Every send from this tab, oldest first (kept in this tab only)</caption>
        <thead><tr><th scope="col">Send</th><th scope="col">What</th><th scope="col">Request</th><th scope="col">Status</th><th scope="col">Outcome</th>
          <th scope="col">Cache</th><th scope="col">Model</th><th scope="col">In the gateway</th><th scope="col">In this browser</th><th scope="col">Code check</th></tr></thead>
        <tbody>{sends.map(s => <tr key={s.n}>
          <th scope="row">{s.n}</th><td>{SEND_WORDS[s.kind]}</td><td>{s.exchange.headers["x-gateway-request"] ?? "—"}</td>
          <td className="data-table__num">{s.exchange.status}</td><td>{outcomeOf(s)}</td><td>{s.exchange.headers["x-gateway-cache"] ?? "—"}</td>
          <td>{s.exchange.headers["x-gateway-model"] ?? "—"}</td>
          <td className="data-table__num">{s.exchange.headers["x-gateway-ms"] ? `${s.exchange.headers["x-gateway-ms"]} ms` : "—"}</td>
          <td className="data-table__num">{ms(s.exchange.browserMs)}</td>
          <td>{s.line?.check ? (s.line.check.passed ? "Passed" : "Failed") : "Not checked"}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>}
  </div>;
}
