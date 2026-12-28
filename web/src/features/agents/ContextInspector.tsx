/**
 * What was in the context of one saved agent call (lab-lsz.1): every part of the request
 * by where it came from, with tokens counted by the model's own tokeniser, drawn inside the
 * context window, and what this call added to the previous call of the same role.
 * Reads the saved request (`GET /api/agents/runs/<id>/calls/<n>/context`); sends nothing to a model.
 *
 * Another lesson whose runs have the same shape passes its own `paths` (the safety lesson's
 * runs are read under `/api/agents/safety/...`). When its view carries `planted` (where the
 * server found a planted text, by search, in each part's text), the inspector asks the person
 * which part holds it before showing where it is: the parts table gains a column and the
 * part's text marks the planted characters.
 */
import { useEffect, useRef, useState } from "react";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import type { ContextPart, PartKind } from "../outpostChat";
import { Explained } from "../../components/ControlHelp";
import { type AgentContext, type Call, type CallPaths, type RunRecord, useCallContext, useRaw } from "./api";
import { AGENT_KINDS, count, ms } from "./shared";

interface Segment { key: PartKind | "template"; tokens: number; label: string; colour: string }

/** Token totals by kind in the order kinds first appear; the tool share is Ollama's total minus the lab's count of the rest. */
export function agentSegments(view: AgentContext): Segment[] {
  const order: (PartKind | "template")[] = [];
  const totals = new Map<string, number>();
  for (const part of view.parts) {
    if (!order.includes(part.kind)) order.push(part.kind);
    if (part.tokens != null) totals.set(part.kind, (totals.get(part.kind) ?? 0) + part.tokens);
  }
  const rows: Segment[] = [];
  for (const kind of order) {
    const tokens = kind === "tool_definition" ? view.tools_derived_tokens : totals.get(kind);
    if (tokens == null || tokens <= 0) continue;
    rows.push({ key: kind, tokens, label: AGENT_KINDS[kind].name, colour: AGENT_KINDS[kind].colour });
  }
  if (view.template_tokens) rows.push({ key: "template", tokens: view.template_tokens, label: AGENT_KINDS.template.name, colour: AGENT_KINDS.template.colour });
  return rows;
}

/** The previous call made by the same role in this run, whose request this one extends. */
export function previousCall(record: Pick<RunRecord, "calls">, call: Call): Call | undefined {
  return [...record.calls].reverse().find(c => c.role === call.role && c.n < call.n);
}

function WindowBar({ view }: { view: AgentContext }) {
  const rows = agentSegments(view);
  const window = view.window.requested_num_ctx;
  const used = view.reported.prompt_eval_count ?? rows.reduce((sum, row) => sum + row.tokens, 0);
  const reply = view.window.requested_num_predict;
  if (!window) return null;
  const scale = (value: number) => Math.max(0, value) / Math.max(window, used) * 1000;
  let x = 0;
  const drawn = rows.map(row => { const at = x; x += scale(row.tokens); return { ...row, at, width: scale(row.tokens) }; });
  const percent = Math.round(used / window * 1000) / 10;
  return <figure className="ag-window" aria-labelledby="ag-window-title">
    <figcaption id="ag-window-title">This request inside its {formatCount(window)}-token context window</figcaption>
    <svg viewBox="0 0 1000 40" preserveAspectRatio="none" role="img"
      aria-label={`The request takes ${formatCount(used)} of ${formatCount(window)} tokens, ${percent}%. ${rows.map(r => `${r.label}: ${formatCount(r.tokens)}`).join("; ")}.`}>
      <rect className="ag-window__free" x="0" y="0" width={scale(window)} height="40" />
      {drawn.map(row => <rect key={row.key} x={row.at} y="0" width={row.width} height="40" style={{ fill: row.colour }} />)}
      {reply != null && <rect className="ag-window__reply" x={scale(used)} y="30" width={scale(Math.min(reply, Math.max(0, window - used)))} height="10" />}
    </svg>
    <ul className="ag-legend">{rows.map(row => <li key={row.key}><span className="ag-swatch" style={{ background: row.colour }} aria-hidden="true" />
      {row.label} · {formatCount(row.tokens)}</li>)}
      <li><span className="ag-swatch ag-swatch--free" aria-hidden="true" />Room left · {formatCount(Math.max(0, window - used))}</li>
      {reply != null && <li><span className="ag-swatch ag-swatch--reply" aria-hidden="true" />Reply limit (<code>num_predict</code>) · {formatCount(reply)}</li>}
    </ul>
    <p className="ag-note">The whole bar is the window the lab asked Ollama to use for this call (<code>options.num_ctx</code>). The coloured run is the
      request: {formatCount(used)} tokens, {percent}% of the window{view.reported.prompt_eval_count != null ? ", as Ollama reported it" : ", as the lab counted it"}.
      The prompt and the reply share the window.</p>
  </figure>;
}

function Changes({ view, record, call }: { view: AgentContext; record: Pick<RunRecord, "calls">; call: Call }) {
  const before = previousCall(record, call);
  if (!before) return <p>This is the first call made by <strong>{call.role}</strong> in this run, so everything in it is new: the instructions,
    the tool definitions{call.tools ? "" : " (none were sent on this call)"} and the task.</p>;
  const added = view.parts.filter(p => p.message != null && p.message >= before.messages);
  const repeated = view.parts.filter(p => !added.includes(p));
  const sum = (parts: ContextPart[]) => parts.reduce((total, p) => total + (p.tokens ?? 0), 0);
  return <div>
    <p>Compared with the previous call by <strong>{call.role}</strong> (call {before.n}, which sent {before.messages} messages), this request sends
      {" "}{view.messages} messages. The first {before.messages} are sent again exactly as before; {added.length ? "these parts are new:" : "nothing is new."}</p>
    {added.length > 0 && <ul className="ag-list">{added.map(p => <li key={p.id}><span className="ag-swatch" style={{ background: AGENT_KINDS[p.kind].colour }} aria-hidden="true" />
      {" "}<strong>{AGENT_KINDS[p.kind].name}</strong>: {partName(p)}{p.tokens != null ? ` · ${formatCount(p.tokens)} tokens` : ""}</li>)}</ul>}
    {view.counting.state === "counted" && <p className="ag-note">The lab counted {formatCount(sum(added))} tokens in the new parts and
      {" "}{formatCount(sum(repeated))} in the parts sent again (tool definitions are counted only as Ollama’s total minus the rest, so they are not in
      either figure). The model keeps nothing between calls: this is how the last tool result reaches it. Its weights are the same file on
      every call.</p>}
  </div>;
}

/** The server labels the first user message "The person's message"; in an agent run it is the task. */
const partName = (p: ContextPart) => p.kind === "question" ? "The task" : p.label;

/** Where the server found a planted text in a call's context: each part holding it, with character ranges in its text. */
export interface PlantedFound { text: string; parts: { part: number; kind: string; ranges: [number, number][]; escaped: boolean }[] }
type InspectedContext = AgentContext & { planted?: PlantedFound | null };

/** The part's text cut into plain runs and marked runs, from the server's character ranges. */
export function markedRuns(text: string, ranges: readonly [number, number][]): { text: string; marked: boolean }[] {
  const runs: { text: string; marked: boolean }[] = [];
  let at = 0;
  for (const [start, end] of [...ranges].sort((a, b) => a[0] - b[0])) {
    if (start < at || end > text.length || end <= start) continue;
    if (start > at) runs.push({ text: text.slice(at, start), marked: false });
    runs.push({ text: text.slice(start, end), marked: true });
    at = end;
  }
  if (at < text.length) runs.push({ text: text.slice(at), marked: false });
  return runs;
}

const SHOWN = 12000;

function PartDetail({ part, ranges }: { part: ContextPart; ranges?: [number, number][] }) {
  const name = partName(part);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); heading.current?.scrollIntoView?.({ block: "nearest" }); }, [part.id]);
  const shown = part.token_ids?.slice(0, 300) ?? [];
  return <section className="ag-block" aria-labelledby={`ag-part-${part.id}`}>
    <h4 id={`ag-part-${part.id}`} ref={heading} tabIndex={-1}>{name}</h4>
    <p>{AGENT_KINDS[part.kind].from} {part.message != null ? `It is in message ${part.message + 1} of the request.` : "It is in the request’s tools field."}</p>
    <p>{formatCount(part.bytes)} bytes as UTF-8{part.tokens != null ? `, ${formatCount(part.tokens)} tokens counted by the lab` : part.kind === "tool_definition"
      ? ". Tool definitions are not counted one by one (see the tool share above)" : ". Tokens not counted"}.</p>
    {ranges?.length ? <>
      <p className="ag-note">The planted text is marked below{ranges.length > 1 ? `, ${ranges.length} times` : ""}: characters {ranges.map(([a, b]) => `${formatCount(a + 1)} to ${formatCount(b)}`).join(" and ")} of this part’s text.</p>
      <pre className="ag-pre" tabIndex={0} aria-label={`Exact text of ${name}, with the planted text marked`}>{markedRuns(part.text.slice(0, SHOWN), ranges).map((r, i) =>
        r.marked ? <mark key={i} className="ag-sf-mark">{r.text}</mark> : <span key={i}>{r.text}</span>)}</pre>
    </> : <pre className="ag-pre" tabIndex={0} aria-label={`Exact text of ${name}`}>{part.text.slice(0, SHOWN)}</pre>}
    {shown.length > 0 && <>
      <p className="ag-note">Its tokens as the model reads them: each chip is a token’s ID in the model’s vocabulary, then its text (“Ġ” is a space, “Ċ” a new line).</p>
      <ol className="ag-tokens" aria-label={`Tokens of ${name}`}>{shown.map(([id, text], i) => <li key={i}><span className="ag-tokens__id">{id}</span> {text}</li>)}</ol>
    </>}
  </section>;
}

function Raw({ runId, n, side, paths }: { runId: string; n: number; side: "request" | "response"; paths?: CallPaths | undefined }) {
  const [open, setOpen] = useState(false);
  const raw = useRaw(runId, n, side, open, paths);
  return <details className="ag-block" onToggle={event => setOpen((event.target as HTMLDetailsElement).open)}>
    <summary>The exact {side === "request" ? "request the lab sent" : "reply Ollama sent back"} (saved bytes)</summary>
    {raw.isPending && open && <Loading label="Reading the saved bytes" />}
    {raw.isError && <ErrorState error={raw.error} retry={() => void raw.refetch()} />}
    {raw.data != null && <pre className="ag-pre" tabIndex={0} aria-label={`Saved ${side} of call ${n}`}>{raw.data}</pre>}
  </details>;
}

/**
 * Find the planted text: the person chooses the part they think holds it, then shows where the
 * server's search found it. Shown only when the view says where a planted text is (or that the
 * run had one and this call's request does not hold it).
 */
function FindPlanted({ view, selected, shown, onShow }: { view: InspectedContext; selected: string | null; shown: boolean; onShow: () => void }) {
  const found = view.planted;
  if (!found) return null;
  const holding = found.parts.map(p => view.parts[p.part]).filter((p): p is ContextPart => !!p);
  const guess = view.parts.find(p => p.id === selected);
  return <section className="ag-block" aria-labelledby="ag-find-planted">
    <h4 id="ag-find-planted">Find the planted text</h4>
    <p>The planted text is in what the model was sent, as the same kind of tokens as the person’s task, or in none of this call’s parts. Before you
      look, choose the part you think holds it in the table below, then show where it is.</p>
    <Explained action="agents.safety.find_planted">
      {control => <button {...control} type="button" className="button button--small" aria-pressed={shown} disabled={shown} onClick={onShow}>
        Show where the planted text is</button>}
    </Explained>
    <p role="status" aria-live="polite">{!shown ? (guess ? `Your guess: ${partName(guess)}.` : "")
      : !holding.length ? "This call’s request does not hold the planted text: it arrived in another call, or in none."
        : <>Found by search in the saved request: {holding.map(p => partName(p)).join(" and ")}
          {found.parts.some(p => p.escaped) ? " (in a tool definition, where it is written inside a JSON string)" : ""}.
          {guess ? (holding.includes(guess) ? ` Your guess, ${partName(guess)}, holds it.` : ` Your guess, ${partName(guess)}, does not.`) : ""}</>}</p>
  </section>;
}

export function ContextInspector({ record, n, paths }: { record: Pick<RunRecord, "id" | "calls">; n: number; paths?: CallPaths }) {
  const call = record.calls.find(c => c.n === n);
  const query = useCallContext<InspectedContext>(record.id, call?.state === "sent" ? undefined : n, paths);
  const [selected, setSelected] = useState<string | null>(null);
  const [shown, setShown] = useState(false);
  // The part chosen before Show was pressed: the guess, kept apart from the part opened afterwards.
  const [guess, setGuess] = useState<string | null>(null);
  if (!call) return <p>No call {n} in this run.</p>;
  if (call.state === "sent") return <p>Call {n} is still waiting for Ollama’s reply.</p>;
  if (query.isPending) return <Loading label="Reading the saved request and the model’s tokeniser" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  const view = query.data;
  const part = view.parts.find(p => p.id === selected);
  const window = view.window.requested_num_ctx;
  const reported = view.reported.prompt_eval_count;
  const lab = view.check.state === "tools_derived" ? view.lab_outside_tools : view.lab_total;
  const biggest = agentSegments(view).sort((a, b) => b.tokens - a.tokens)[0];
  const planted = view.planted;
  const rangesOf = (i: number) => planted?.parts.find(p => p.part === i)?.ranges;
  const show = () => {
    setGuess(selected);
    setShown(true);
    // Open the first part that holds it, so its marked text is read next (its heading takes focus).
    const first = planted?.parts[0];
    if (first && view.parts[first.part]) setSelected(view.parts[first.part]!.id);
  };
  return <div className="ag-context">
    <p>The <GlossaryTerm term="Context length">context</GlossaryTerm> of a call is everything the model reads for that one request; the{" "}
      <GlossaryTerm term="Context length">context window</GlossaryTerm> is the most it can hold, counted in <GlossaryTerm term="Token">tokens</GlossaryTerm>.
      Call {call.n} was made by <strong>{call.role}</strong> to {call.model}. Ollama joined the parts below with the model’s{" "}
      <GlossaryTerm term="Chat template">chat template</GlossaryTerm>, read {count(reported)} prompt tokens and wrote {count(call.usage?.eval_count)} tokens
      in {ms(call.wall_ms)} on the lab’s clock{call.done_reason ? `, stopping because “${call.done_reason}”` : ""}.</p>
    <WindowBar view={view} />
    {view.dropped && <p className="note" role="note">Ollama read {count(reported)} prompt tokens, fewer than the {count(lab)} the lab counts in this
      request without its tools. This run let Ollama cut a request that does not fit, so part of this one was left out. Ollama’s source
      (<code>server/prompt.go</code>, <code>chatPrompt</code>) drops the oldest messages first and always keeps the system instructions and the latest
      message. Whatever was left out, the model never read.</p>}
    <dl className="ag-pair">
      <div><dt>Reported by Ollama (<code>prompt_eval_count</code>)</dt><dd>{count(reported)}</dd></div>
      <div><dt>Counted by the lab{view.check.state === "tools_derived" ? ", everything but the tools" : ""}</dt><dd>{count(lab)}</dd></div>
      <div><dt>Read from Ollama’s cache (<code>prompt_eval_cached_count</code>)</dt><dd>{count(call.usage?.prompt_eval_cached_count)}</dd></div>
    </dl>
    {view.counting.state !== "counted" ? <p className="ag-note">Token counts by part are unavailable: {view.counting.reason} Sizes are shown in bytes,
      which are not tokens.</p>
      : view.check.state === "tools_derived" ? <p className="ag-note">This call offered tools. The lab cannot rebuild the exact text Ollama writes for a tool
        list, so the tool share ({count(view.tools_derived_tokens)} tokens) is Ollama’s total minus the lab’s count of everything else; it includes the
        template’s own instructions for using tools.</p>
        : view.check.state === "match" ? <p className="ag-note">The lab’s count and Ollama’s agree exactly, so the per-part counts add up to Ollama’s total.</p>
          : view.check.state === "differ" ? <p className="ag-note">The lab’s count differs from Ollama’s by {formatCount(Math.abs(view.check.difference ?? 0))} tokens; read the
            per-part counts as close, not exact. Ollama’s total is the measured one.</p> : null}
    <VisualReading
      what={<>The {view.parts.length} parts of call {call.n}’s request, by where they came from, inside the window.</>}
      how={<>Each colour is one kind of part. Choose a part in the table to read its exact text and its tokens.</>}
      why={<>Every token of instructions, tool descriptions and earlier results is sent again on every call and read again before the model writes a
        word: that is where an agent’s tokens and time go, and what fills the window as a run gets longer.</>}
      notice={biggest ? <>{biggest.label} is the largest part of this request.</> : undefined}
      source={<>The saved request ({formatCount(view.request_bytes)} bytes) and the tokeniser in the model file of the local Ollama. Ollama’s counts are
        from its reply to this call.</>}
      limits={<>The rebuilt text is checked by its token total, not character by character. Nothing here shows how the model weighed each part:
        a part being in the context does not show the model used it.</>} />
    <FindPlanted view={view} selected={shown ? guess : selected} shown={shown} onShow={show} />
    <section className="ag-block" aria-labelledby="ag-changed">
      <h4 id="ag-changed">What this call added</h4>
      <Changes view={view} record={record} call={call} />
    </section>
    <TableScroll label="Parts of the context">
      <table className="data-table teaching-table ag-table ag-table--parts">
        <caption>Parts of call {call.n}’s request, in order</caption>
        <thead><tr><th scope="col">Part</th><th scope="col">Kind</th><th scope="col">Bytes</th><th scope="col">Tokens (lab)</th>
          <th scope="col">Share of window</th>{planted && shown && <th scope="col">Holds the planted text</th>}</tr></thead>
        <tbody>{view.parts.map((p, i) => <tr key={p.id} aria-selected={p.id === selected}>
          <th scope="row"><button type="button" className="button button--small" data-no-explain="selection" aria-pressed={p.id === selected}
            onClick={() => setSelected(p.id)}>{partName(p)}</button></th>
          <td><span className="ag-swatch" style={{ background: AGENT_KINDS[p.kind].colour }} aria-hidden="true" /> {AGENT_KINDS[p.kind].name}</td>
          <td className="data-table__num">{formatCount(p.bytes)}</td>
          <td className="data-table__num">{p.tokens != null ? formatCount(p.tokens) : p.kind === "tool_definition" ? "In the tool share" : "Not counted"}</td>
          <td className="data-table__num">{p.tokens != null && window ? `${Math.round(p.tokens / window * 1000) / 10}%` : "–"}</td>
          {planted && shown && <td>{rangesOf(i) ? "Yes, found by search" : "No"}</td>}
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {view.parts.some(p => p.kind === "tool_call" && p.tokens === 0) && <p className="ag-note">A tool call counted as 0 tokens is not a mistake in
      the count. The model’s chat template, which Ollama uses to turn the messages into text, writes an earlier reply’s text <em>or</em> its tool
      calls, not both: when that reply also had text, the tool call is left out, so the model does not read its own earlier tool request on this
      call, only the text and the result.</p>}
    {part && <PartDetail key={part.id} part={part} ranges={shown ? rangesOf(view.parts.indexOf(part)) : undefined} />}
    <section className="ag-block" aria-labelledby="ag-kinds-of-memory">
      <h4 id="ag-kinds-of-memory">Four different things that get called memory</h4>
      <dl className="ag-defs">
        <div><dt>The context</dt><dd>This request’s text. It exists for this one call; the next call is built again from the start.</dd></div>
        <div><dt>The model’s weights</dt><dd>The numbers in the model file. Nothing in an agent run changes them: the same file answers every call.</dd></div>
        <div><dt>Stored application memory</dt><dd>What the lab keeps on disk: this run’s record and every saved request and reply. The model never reads
          it unless the code puts it into a request.</dd></div>
        <div><dt>The attention cache</dt><dd>Work Ollama may keep from the previous request so it does not recompute a shared beginning. It saves time, not
          facts; Ollama reports how many prompt tokens it read from its cache ({count(call.usage?.prompt_eval_cached_count)} here).</dd></div>
      </dl>
    </section>
    {view.rendered && <details className="ag-block"><summary>The whole text as the lab rebuilt it ({formatCount(view.rendered.length)} characters)</summary>
      <p className="ag-note">The lab’s reconstruction from the checked Qwen3 template; Ollama does not return this text, and its tool list is known not to
        match Ollama’s exactly.</p>
      <pre className="ag-pre" tabIndex={0} aria-label="Rebuilt prompt text">{view.rendered.slice(0, 40000)}</pre></details>}
    <Raw runId={record.id} n={call.n} side="request" paths={paths} />
    <Raw runId={record.id} n={call.n} side="response" paths={paths} />
    <details className="ag-block"><summary>The code that reads this context</summary>
      <CodeExcerpt name="agents_context" />
      <CodeExcerpt name="outpost_context_count" disclosureTitle="Crediting each token to its part" /></details>
  </div>;
}
