/**
 * What was in the context of one recorded request: each labelled part with its size,
 * drawn against the model's context window, checked against the count Ollama reported.
 * Reads only the saved request and the local model files (`GET /api/outpost-chat/context`);
 * it never sends anything to a model.
 */

import { useEffect, useRef, useState } from "react";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { KINDS } from "./kinds";
import { useContextView } from "./queries";
import type { ContextPart, ContextView as View, PartKind } from "./types";
import "./outpostChat.css";
import { shortId } from "../../components/recordNames";

const n = (value: number | null | undefined) => value == null ? "Unavailable" : formatCount(value);
/** A share of the window as a percentage with one decimal; a share under 0.1% says so rather than "0%". */
const share = (tokens: number, window: number) => tokens / window < 0.001 ? "under 0.1%" : `${Math.round(tokens / window * 1000) / 10}%`;

interface Segment { key: PartKind | "template" | "free"; tokens: number; label: string; colour: string; derived?: boolean }

/** The tool share is Ollama's total minus the lab's count of everything else, so it holds the template's own tool
 * instructions ("# Tools" … "<tool_call>") as well as the definitions. */
export const TOOL_SHARE = "Tool definitions and the template’s tool instructions (Ollama’s total minus the lab’s count)";

/** Token totals by kind, in the order the kinds first appear in the request, then the template's own tokens. */
export function segments(view: View): Segment[] {
  const order: (PartKind | "template")[] = [];
  const totals = new Map<string, number>();
  for (const part of view.parts) {
    if (!order.includes(part.kind)) order.push(part.kind);
    if (part.tokens != null) totals.set(part.kind, (totals.get(part.kind) ?? 0) + part.tokens);
  }
  const rows: Segment[] = [];
  for (const kind of order) {
    const tokens = kind === "tool_definition" ? view.tools_derived_tokens : totals.get(kind);
    if (tokens == null) continue;
    const derived = kind === "tool_definition";
    rows.push({ key: kind, tokens, label: derived ? TOOL_SHARE : KINDS[kind].name, colour: KINDS[kind].colour, derived });
  }
  if (view.template_tokens) rows.push({ key: "template", tokens: view.template_tokens, label: KINDS.template.name, colour: KINDS.template.colour });
  return rows;
}

function WindowBar({ view }: { view: View }) {
  const rows = segments(view);
  const used = view.reported.prompt_eval_count ?? view.lab_total ?? rows.reduce((sum, row) => sum + row.tokens, 0);
  const window = view.window.requested_num_ctx ?? view.window.trained_context_length;
  const reply = view.window.requested_num_predict;
  if (!window || !used) return null;
  const scale = (value: number) => Math.max(0, value) / Math.max(window, used) * 1000;
  let x = 0;
  const drawn = rows.map(row => { const at = x; x += scale(row.tokens); return { ...row, at, width: scale(row.tokens) }; });
  const percent = Math.round(used / window * 1000) / 10;
  const windowSource = view.window.requested_num_ctx
    ? <>the window Outpost asked Ollama to use in this request (<code>options.num_ctx</code>)</>
    : <>the longest context the model file says it was built for (<code>context_length</code>); the request set no <code>num_ctx</code>, so the window Ollama actually used is not in the evidence</>;
  return <figure className="oc-window" aria-labelledby="oc-window-title">
    <figcaption id="oc-window-title">The prompt inside a {formatCount(window)}-token context window</figcaption>
    <svg viewBox="0 0 1000 40" preserveAspectRatio="none" role="img"
      aria-label={`The prompt takes ${formatCount(used)} of ${formatCount(window)} tokens, ${percent}%. ${rows.map(r => `${r.label}: ${formatCount(r.tokens)}`).join("; ")}.`}>
      <rect className="oc-window__free" x="0" y="0" width={scale(window)} height="40" />
      {drawn.map(row => <rect key={row.key} x={row.at} y="0" width={row.width} height="40" style={{ fill: row.colour }} />)}
      {reply != null && <rect className="oc-window__reply" x={scale(used)} y="30" width={scale(Math.min(reply, Math.max(0, window - used)))} height="10" />}
    </svg>
    <p className="oc-small">The same prompt alone, stretched to the full width so each part can be compared:</p>
    <svg viewBox="0 0 1000 40" preserveAspectRatio="none" aria-hidden="true">
      {(() => { let at = 0; const total = rows.reduce((sum, row) => sum + row.tokens, 0) || 1;
        return rows.map(row => { const width = row.tokens / total * 1000; const x0 = at; at += width;
          return <rect key={row.key} x={x0} y="0" width={width} height="40" style={{ fill: row.colour }} />; }); })()}
    </svg>
    <ul className="oc-legend">{rows.map(row => <li key={row.key}><span className="oc-swatch" style={{ background: row.colour }} aria-hidden="true" />
      {row.label} · {formatCount(row.tokens)}</li>)}
      <li><span className="oc-swatch oc-swatch--free" aria-hidden="true" />Room left · {formatCount(Math.max(0, window - used))}</li>
      {reply != null && <li><span className="oc-swatch oc-swatch--reply" aria-hidden="true" />Reply limit asked for, <code>num_predict</code> · {formatCount(reply)}</li>}
    </ul>
    <p>The whole bar is {windowSource}. The coloured run is the prompt: {formatCount(used)} tokens, {percent}% of the window
      {view.reported.prompt_eval_count != null ? ", as Ollama reported it" : ", as the lab counted it"}. The parts are grouped by kind in the order
      they first appear in the request; the template’s marker tokens are gathered at the end. The thin strip after the prompt is the reply limit:
      the prompt and the reply share the window.</p>
  </figure>;
}

const short = (digest: string | null) => digest ? `${shortId(digest, "digest")}…` : "none";

/** Whether the lab counted with the model file the recording names. Only then is the count a check of Ollama's. */
function ModelIdentity({ view }: { view: View }) {
  const identity = view.model_identity;
  if (identity.state === "same") return <p className="oc-small">Counted with the model file the recording names: Ollama lists this tag under the
    same digest now ({short(identity.installed)}) as when the session was recorded.</p>;
  return <p className="note" role="note">{identity.state === "different"
    ? <>Counted with the model now installed under this tag, which is not the one recorded (recorded {short(identity.recorded)}, installed now {short(identity.installed)}).</>
    : identity.state === "not_recorded"
      ? <>Counted with the model now installed under this tag ({short(identity.installed)}). The recording does not say which model file it used, so the lab cannot tell whether it is the same one.</>
      : <>Counted with the model now installed under this tag. The lab could not read which digest Ollama lists it under, so it cannot tell whether it is the one recorded ({short(identity.recorded)}).</>}
    {" "}The two counts below are therefore shown side by side, not as a check of each other.</p>;
}

function CountCheck({ view }: { view: View }) {
  const reported = view.reported.prompt_eval_count;
  if (view.counting.state === "too_long") return <p className="oc-note">{view.counting.reason} Ollama reported {n(reported)} prompt tokens for it.
    Sizes below are in UTF-8 bytes, which are not tokens.</p>;
  if (view.counting.state !== "counted") return <p className="oc-note">Token counts are unavailable for this request: {view.counting.reason} Sizes below are
    in UTF-8 bytes, which are not tokens. Ollama’s own total, when it reported one, is {n(reported)} prompt tokens.</p>;
  const lab = view.check.state === "tools_derived" ? view.lab_outside_tools : view.lab_total;
  const checked = view.model_identity.state === "same";
  return <div className="oc-check">
    <ModelIdentity view={view} />
    <dl className="oc-pair">
      <div><dt>Reported by Ollama (<code>prompt_eval_count</code>)</dt><dd>{n(reported)}</dd></div>
      <div><dt>Counted by the lab{view.check.state === "tools_derived" ? ", everything but the tool definitions" : ""}</dt><dd>{n(lab)}</dd></div>
    </dl>
    {checked && view.check.state === "match" && <p>The two agree exactly. The lab rebuilt the text Ollama made from this request and tokenised it with the
      model’s own tokeniser, so the per-part counts below add up to Ollama’s total.</p>}
    {checked && view.check.state === "differ" && <p role="alert">The two differ by {n(Math.abs(view.check.difference ?? 0))} tokens. The lab’s rebuilt text is not
      exactly what Ollama made for this request, so read the per-part counts as close, not exact. Ollama’s total is the measured one.</p>}
    {view.check.state === "tools_derived" && <p>This request offered tools. The lab could not rebuild the exact text Ollama writes for a tool list
      (it tried several forms on this Mac and none matched Ollama’s counts), so it does not count the tool definitions itself. Their share,
      {" "}{n(view.tools_derived_tokens)} tokens, is Ollama’s total minus the lab’s count of everything else, so it also holds the template’s own
      instructions for using tools (the text from “# Tools” to the <code>&lt;tool_call&gt;</code> example).{checked ? " Without tools, the lab’s count matched Ollama’s exactly on every request it was checked against." : ""}</p>}
    {view.check.state === "no_report" && <p>Ollama reported no prompt count for this exchange (it may have stopped early), so the lab’s count cannot be checked.</p>}
    <p className="oc-small">How the lab counts: it reads the tokeniser (every token’s text and the merge list) from the start of the model file Ollama
      runs, {view.counting.tokeniser?.name ? <>“{view.counting.tokeniser.name}”, </> : null}writes out the request with the model’s chat template, splits that
      text into tokens and credits each token to the part its first character came from.
      {view.crossing_tokens ? ` ${formatCount(view.crossing_tokens)} tokens run across the end of one part into the next; each is credited to the part where it starts.` : ""}</p>
  </div>;
}

/** Outpost's passage limits for chat, read (read only) from Outpost's source; see docs/concepts/context-and-comparison.md. */
const OUTPOST_LIMITS_READ_AT = "ddee6baf25e923bf90b41a313a6de29c37dd9138";

function Truncation({ view }: { view: View }) {
  const window = view.window.requested_num_ctx;
  const reported = view.reported.prompt_eval_count;
  const lab = view.lab_total ?? view.lab_outside_tools;
  const counts = [reported, lab].filter((value): value is number => value != null);
  const used = counts.length ? Math.max(...counts) : null;
  return <section className="oc-block" aria-labelledby="oc-cut">
    <h4 id="oc-cut">Was anything cut?</h4>
    <ul>
      <li>Ollama does not report whether it cut a prompt to fit, and its <code>prompt_eval_count</code> is counted after any cutting, so the lab
        cannot see a cut directly.{" "}{view.truncate === false
        ? <>This request set <code>truncate: false</code>{view.shift === false ? <> and <code>shift: false</code></> : null}. Outpost’s code says this
          makes a prompt that does not fit be refused rather than cut; Ollama’s chat API page does not document these fields.</>
        : <>This request did not set <code>truncate: false</code>, so this evidence does not show what Ollama would do with a prompt longer than the window.</>}</li>
      {window != null && used != null && <li>{used <= window
        ? <>The larger of the lab’s count ({n(lab)}) and Ollama’s ({n(reported)}) is {formatCount(used)} tokens, inside the requested window
          ({formatCount(window)}), leaving {formatCount(window - used)} tokens for the reply.{lab == null ? " The lab did not count this request, so this rests on Ollama’s count alone." : ""}</>
        : <>The larger of the lab’s count ({n(lab)}) and Ollama’s ({n(reported)}) is {formatCount(used)} tokens, longer than the requested window
          ({formatCount(window)}): part of it may have been cut or the request refused.</>}</li>}
      <li>Before the request was made, Outpost itself chooses what to send. In chat, Outpost keeps at most 5 passages (24 when the question is limited
        to chosen documents) and the passage text its <code>answers.contextChars</code> setting allows (6,000 characters by default; the first passage
        is kept even when it alone is longer). It can also leave older messages of a long conversation out. Anything it left out never reached the
        recorder, so it cannot be shown here. The saved Outpost answer reports how many earlier messages it omitted. (Read from Outpost’s
        <code> apps/server/src/modules/chat/run.ts</code> at commit {shortId(OUTPOST_LIMITS_READ_AT, "revision")}; a later Outpost may differ.)</li>
      <li>{view.stop_reason === "length"
        ? <>Ollama stopped the reply at the reply limit (<code>done_reason: length</code>): the answer may be cut short.</>
        : <>Ollama’s reported stop reason: {view.stop_reason ?? "unavailable"}.</>}</li>
    </ul>
  </section>;
}

function PartDetail({ part, view }: { part: ContextPart; view: View }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); heading.current?.scrollIntoView?.({ block: "nearest" }); }, [part.id]);
  const shown = part.token_ids?.slice(0, 300) ?? [];
  return <section className="oc-block oc-detail" aria-labelledby={`oc-detail-${part.id}`}>
    <h4 id={`oc-detail-${part.id}`} ref={heading} tabIndex={-1}>{part.label}</h4>
    <p>{KINDS[part.kind].from} {part.message != null ? `It is in message ${part.message + 1} of the request.` : "It is in the request’s tools field."}</p>
    <p>{formatCount(part.bytes)} bytes as UTF-8{part.tokens != null ? `, ${formatCount(part.tokens)} tokens counted by the lab` : part.kind === "tool_definition"
      ? ". Not counted one by one: see the tool share above" : ". Tokens not counted"}.</p>
    <h5>Exact text</h5>
    <pre className="oc-text" tabIndex={0} aria-label={`Exact text of ${part.label}`}>{part.text.slice(0, 12000)}</pre>
    {part.text.length > 12000 && <p>Shortened here; the exact bytes are in the recorded request.</p>}
    {shown.length > 0 && <>
      <h5>Its tokens, as the model reads them</h5>
      <p className="oc-small">Each chip is one token: its ID in the model’s vocabulary, then its text. In the tokeniser’s own spelling “Ġ” stands for a
        space and “Ċ” for a new line. {view.counting.tokeniser ? "IDs come from the model file Ollama runs." : ""}</p>
      <ol className="oc-tokens" aria-label={`Tokens of ${part.label}`}>{shown.map(([id, text], i) =>
        <li key={i}><span className="oc-tokens__id">{id}</span> {text}</li>)}</ol>
      {(part.token_ids?.length ?? 0) > shown.length && <p>Showing the first {shown.length} of {formatCount(part.token_ids!.length)} tokens.</p>}
    </>}
  </section>;
}

export function ContextPanel({ view }: { view: View }) {
  const [selected, setSelected] = useState<string | null>(null);
  const part = view.parts.find(p => p.id === selected);
  const window = view.window.requested_num_ctx ?? view.window.trained_context_length;
  const used = view.reported.prompt_eval_count ?? view.lab_total;
  return <div className="oc-context">
    <p>A language model reads one long run of text and continues it. Everything in that run for this request is its <GlossaryTerm term="Context length">context</GlossaryTerm>,
      and the most it can hold at once is its <GlossaryTerm term="Context length">context window</GlossaryTerm>, measured in{" "}
      <GlossaryTerm term="Token">tokens</GlossaryTerm>. Outpost builds the context from parts: a <GlossaryTerm term="System prompt">system prompt</GlossaryTerm> of
      standing instructions, <GlossaryTerm term="Tool definition">tool definitions</GlossaryTerm> describing what it can look up, earlier turns, and{" "}
      <GlossaryTerm term="Retrieved passage">retrieved passages</GlossaryTerm> from the person’s documents, then the question. Ollama joins them with the
      model’s <GlossaryTerm term="Chat template">chat template</GlossaryTerm>. The model keeps nothing between requests: whatever is not in this run, it cannot read.</p>
    {(view.replaced_characters ?? 0) > 0 && <p role="note">{view.replaced_characters === 1
      ? "One character in this request could not be shown"
      : `${formatCount(view.replaced_characters!)} characters in this request could not be shown`}: {view.replaced_characters === 1
      ? "it is" : "each is"} half of a character pair with no partner (written <code>\ud800</code> or similar), which UTF-8 text cannot hold. Here
      each is shown as �, the replacement character, and the
      bytes and tokens below count it that way. The recorded request keeps its bytes exactly as they were sent.</p>}
    <CountCheck view={view} />
    <WindowBar view={view} />
    <VisualReading
      what={<>The {view.parts.length} parts of the request Outpost sent to Ollama for {view.model}, each sized in tokens, inside the window.</>}
      how={<>Each colour is one kind of part; its length is its share of the window. Choose a part in the table to read its exact text and tokens.</>}
      why={<>The window is shared: every token of instructions, tools and passages is room the question and the reply cannot use, and it is work the model does before its first word.</>}
      notice={used != null && window ? <>{segments(view).sort((a, b) => b.tokens - a.tokens)[0]?.label ?? "No part"} is the largest part here.
        The question itself is a small share of what the model reads.</> : undefined}
      source={<>The recorded request ({formatCount(view.request_bytes)} bytes, SHA-256 {shortId(view.request_sha256, "digest")}…) and the model files in the local
        Ollama folder. Ollama’s count is from its final streamed message for this exchange.</>}
      limits={<>The lab cannot see inside Ollama: the text it rebuilds is checked by its token total, not compared character by character. Attention,
        activations and whether Ollama reused cached work are not in this evidence. A passage being in the context does not show the model used it.</>} />
    <Truncation view={view} />
    <TableScroll label="Parts of the context">
      <table className="data-table teaching-table oc-table oc-table--parts">
        <caption>Parts of the context, in the order they appear in the request</caption>
        <thead><tr><th scope="col">Part</th><th scope="col">Kind</th><th scope="col">Bytes</th><th scope="col">Tokens (lab)</th><th scope="col">Share of window</th></tr></thead>
        <tbody>{view.parts.map(p => <tr key={p.id} aria-selected={p.id === selected}>
          <th scope="row"><button type="button" className="button button--small oc-part" data-no-explain="selection" aria-pressed={p.id === selected}
            onClick={() => setSelected(p.id)}>{p.label}</button></th>
          <td><span className="oc-swatch" style={{ background: KINDS[p.kind].colour }} aria-hidden="true" />{KINDS[p.kind].name}</td>
          <td>{formatCount(p.bytes)}</td>
          <td>{p.tokens != null ? formatCount(p.tokens) : p.kind === "tool_definition" ? "See tool share" : "Not counted"}</td>
          <td>{p.tokens != null && window ? share(p.tokens, window) : "–"}</td>
        </tr>)}
          {view.tools_derived_tokens != null && <tr><th scope="row">{TOOL_SHARE}</th><td><span className="oc-swatch" style={{ background: KINDS.tool_definition.colour }} aria-hidden="true" />{KINDS.tool_definition.name}</td>
            <td>–</td><td>{formatCount(view.tools_derived_tokens)} (derived)</td><td>{window ? share(view.tools_derived_tokens, window) : "–"}</td></tr>}
          {view.template_tokens != null && <tr><th scope="row">Template wrapping</th><td><span className="oc-swatch" style={{ background: KINDS.template.colour }} aria-hidden="true" />{KINDS.template.name}</td>
            <td>–</td><td>{formatCount(view.template_tokens)}</td><td>{window ? share(view.template_tokens, window) : "–"}</td></tr>}
        </tbody>
      </table>
    </TableScroll>
    {!view.pack_recognised && view.parts.some(p => p.kind === "question") && <p className="oc-small">No Outpost source pack was recognised in this request,
      so any passages are counted inside the message they arrived in.</p>}
    {part && <PartDetail key={part.id} part={part} view={view} />}
    {view.rendered && <details className="oc-block"><summary>The whole text as the lab rebuilt it ({formatCount(view.rendered.length)} characters)</summary>
      <p className="oc-small">This is the lab’s reconstruction of what Ollama gives the model, from the checked Qwen3 template. Ollama does not return this text.
        {view.check.state === "tools_derived" ? " Its tool list is the lab’s best attempt and is known not to match Ollama’s exactly." : ""}</p>
      <pre className="oc-text" tabIndex={0} aria-label="Rebuilt prompt text">{view.rendered.slice(0, 40000)}</pre></details>}
    <details className="oc-block"><summary>The code that counts</summary>
      <CodeExcerpt name="outpost_context_count" /><CodeExcerpt name="outpost_template" disclosureTitle="The chat template, part by part" />
      <CodeExcerpt name="outpost_bpe" disclosureTitle="Encoding with the model’s merges" /></details>
  </div>;
}

export function ContextView({ sid, eid }: { sid: string; eid: string }) {
  const query = useContextView(sid, eid);
  return <section className="rec-section" aria-labelledby="oc-context-title">
    <h3 id="oc-context-title">What was in the context</h3>
    {query.isPending && <Loading label="Reading the request and the model’s tokeniser" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {query.data && (query.data.parts.length
      ? <ContextPanel view={query.data} />
      : <p>This request carried no messages or tools, so there is nothing to divide into parts.</p>)}
  </section>;
}
