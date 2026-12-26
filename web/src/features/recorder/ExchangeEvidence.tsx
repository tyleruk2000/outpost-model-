import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import { DataText, Facts, object } from "./Display";
import { readReply, recognisePack, requestFields, unpack } from "./evidence";
import { ContextView } from "../outpostChat/ContextView";
import { bodyPath, useBody } from "./queries";
import type { BodyPreview, Exchange } from "./types";

export type Stage = "question" | "passages" | "messages" | "rounds" | "answer" | "context";
type Size = [string, number | null];
const encoder = new TextEncoder();
const measurementNumber = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 6 });

function Chart({ title, description, rows, unit }: { title: string; description: string; rows: Size[]; unit: string }) {
  const available = rows.flatMap(([label, value]) => value != null ? [{ label, value }] : []);
  const max = Math.max(0, ...available.map(row => row.value));
  const largest = available.filter(row => row.value === max);
  const labels = largest.map(row => row.label).join(", ");
  return <figure className="rec-chart" aria-label={title}><figcaption>{title}</figcaption>
    <p>{description}</p>
    {largest.length > 0 ? <p>{labels} {largest.length === 1 ? "has the largest recorded value" : "share the largest recorded value"} in this figure, {measurementNumber.format(max)} {unit}. A full bar is relative to this figure.</p>
      : <p>No measurements were retained for this figure.</p>}
    <dl>{rows.map(([label, value]) => <div key={label}><dt>{label}</dt>
      <dd>{value == null ? "Unavailable" : <>{measurementNumber.format(value)} {unit}
        <svg aria-hidden="true" viewBox="0 0 100 5" preserveAspectRatio="none"><rect x="0" y="0" height="5" width={max > 0 ? value * 100 / max : 0} /></svg></>}</dd>
    </div>)}</dl></figure>;
}

function Measurements({ x }: { x: Exchange }) {
  const reported = x.backend_timings_ns;
  const native = x.protocol === "native";
  return <section className="rec-section"><h3>Measurements for this exchange</h3>
    <Chart title="Recorded HTTP body sizes" description="Compare the captured request and response bodies in bytes. A body can include fields and protocol data as well as visible text. The response size can be partial if the exchange was interrupted."
      rows={[["Request", x.request_bytes], ["Response", x.state === "recording" ? null : x.response_bytes]]} unit="bytes" />
    <Chart title="Recorder clock" description="Both rows are elapsed milliseconds from just after the recorder saved the request. The first body byte can be protocol data before a visible word. The final reading includes writing the response."
      unit="ms" rows={[["First response body byte", x.first_byte_ms], ["Elapsed through body close", x.elapsed_ms]]} />
    <Chart title="Durations reported by Ollama" description="These readings are in nanoseconds, or billionths of a second, and come from Ollama, separate from the recorder clock. The phase rows show where the backend reported time. Some of the total can remain unexplained."
      unit="ns" rows={Object.entries({ Total: reported.total_duration, Loading: reported.load_duration,
      "Evaluating the prompt": reported.prompt_eval_duration, "Generating the reply": reported.eval_duration }).map(([k, v]) => [k, v ?? null])} />
    <h4>Token totals reported by the backend</h4>
    <Facts rows={native ? [["Prompt (prompt_eval_count)", x.usage.prompt_eval_count], ["Generated (eval_count)", x.usage.eval_count]]
      : [["Prompt (prompt_tokens)", x.usage.prompt_tokens], ["Generated (completion_tokens)", x.usage.completion_tokens], ["Total (total_tokens)", x.usage.total_tokens]]} />
    <p>A token is a model input or output unit. One streamed piece may carry several, part of one, or only metadata. Per-message token counts, hidden reasoning, activations and the backend’s rendered template are unavailable from these measurements.</p>
    {x.summary_unavailable && <p>Some response events could not be summarised. Inspect the saved body.</p>}
  </section>;
}

function BodyDetails({ data, sid, x, kind }: { data: BodyPreview; sid: string; x: Exchange; kind: "request" | "response" }) {
  const { text, completeText } = unpack(data);
  return <details className="rec-raw"><summary>Raw {kind} body · {data.total_bytes.toLocaleString("en-GB")} bytes</summary>
    <p>{data.shown_bytes} of {data.total_bytes} recorded bytes in this preview.{data.truncated && " The byte preview is truncated."}</p>
    {!data.truncated && text !== null && !completeText && <p>Only the readable UTF-8 prefix can be displayed. The attachment retains all recorded bytes.</p>}
    {text === null ? <p>This body cannot be previewed as UTF-8 text.</p> : <DataText value={text} label={`Raw ${kind} text`} />}
    {kind === "request" ? <Explained action="recorder.exchange.download_request">
      {control => <a {...control} href={bodyPath(sid, x.id, kind) + "?download=true"} target="_blank" rel="noreferrer">Download exact request bytes</a>}
    </Explained> : <Explained action="recorder.exchange.download_response">
      {control => <a {...control} href={bodyPath(sid, x.id, kind) + "?download=true"} target="_blank" rel="noreferrer">Download exact response bytes</a>}
    </Explained>}
  </details>;
}

export function ExchangeEvidence({ sid, x, stage, sourceRevision }: { sid: string; x: Exchange; stage: Stage; sourceRevision: string }) {
  const request = useBody(sid, x.id, "request", false);
  const response = useBody(sid, x.id, "response", x.state === "recording");
  const req = request.data && unpack(request.data);
  const body = req?.completeText ? requestFields(req.text) : undefined;
  const messages = Array.isArray(body?.messages) ? body.messages : [];
  const pack = recognisePack(messages, sourceRevision);
  const res = response.data && unpack(response.data);
  const reply = res?.text ? readReply(res.text, x.protocol, !res.completeText) : undefined;
  const hasNativePair = x.protocol === "native" && x.method === "POST" && x.path === "/api/chat"
    && x.state === "complete" && !!request.data && !!response.data;
  const sizes: Size[] = [];
  for (const [index, value] of messages.slice(0, 64).entries()) {
    const message = object(value);
    if (typeof message?.content === "string") sizes.push([`Message ${index + 1} · ${String(message.role)}`, encoder.encode(message.content).length]);
  }
  return <section className="rec-section">
    <h3>{x.method} {x.path}</h3><p>{x.protocol === "native" ? "Native Ollama protocol" : "Compatibility protocol"} · {x.state} · HTTP {x.status ?? "status unavailable"}</p>
    {x.status === null && <p>The recorder saves a request before connecting to Ollama. No returned HTTP status is recorded for this exchange.</p>}
    {x.error && <p role="alert">{x.error}</p>}
    {request.isLoading && <Loading label="Loading request bytes" />}
    {request.isError && <ErrorState error={request.error} retry={() => void request.refetch()} />}
    {response.isLoading && <Loading label="Loading response bytes" />}
    {response.isError && <ErrorState error={response.error} retry={() => void response.refetch()} />}
    {stage === "passages" && request.data && <>
      <h4>Supplied passage pack in the model request</h4>
      {pack !== undefined ? <><p>Inferred by the local Outpost source-envelope parser for revision <code>{sourceRevision}</code>. Headings inside quotations can look like new sources, so this is the whole pack.</p><DataText value={pack} /></>
        : request.data.truncated ? <p>Passage text is unavailable in this truncated request preview. Check the full recorded request and the final Outpost source metadata.</p>
          : <p>No unique passage pack could be classified from this request preview. Read the original messages and the final Outpost source metadata.</p>}
    </>}
    {stage === "messages" && request.data && <>
      <p>These messages come from the recorded Outpost request to Ollama. The system role carries instructions, user messages carry questions or supplied text, and assistant messages can carry earlier replies or requested tool calls. Tool messages carry returned data.</p>
      {messages.length ? <ol className="rec-list">{messages.slice(0, 64).map((value, i) => {
        const m = object(value);
        return <li key={i}><details><summary>Message {i + 1} · {typeof m?.role === "string" ? m.role : "unclassified role"}</summary>
          <h4>{m?.role === "system" ? "System instructions" : m?.role === "tool" ? "Tool result" : m?.role === "assistant" ? "Reply included in this request" : "Message content"}</h4>
          <DataText value={m?.content} label={`Message ${i + 1} content`} />
          {m?.tool_calls !== undefined && <><h4>Tool calls carried in this message</h4><DataText value={m.tool_calls} /></>}
          <details><summary>All message fields</summary><DataText value={value} label={`Message ${i + 1} fields`} /></details></details></li>;
      })}</ol> : <p>No complete message list is available in this preview.</p>}
      {messages.length > 64 && <p>Showing the first 64 messages. Use the exact body for the remainder.</p>}
      <h4>Tool definitions</h4><p>These describe actions the model was offered. A request for a tool and its result appear separately in the captured messages. Later rounds may repeat earlier messages.</p>
      {body ? body.tools === undefined ? <p>No tools field in this request.</p> : <DataText value={body.tools} /> : <p>Unavailable</p>}
      {!!sizes.length && <Chart title="Message content encoded as UTF-8" rows={sizes} unit="bytes"
        description={`Compare the lengths of ${sizes.length} text content fields from the first ${Math.min(64, messages.length)} messages. Each bar counts bytes after encoding the content as UTF-8. JSON keys, escaping, roles and tools also take space in the full request.`} />}
    </>}
    {(stage === "answer" || stage === "rounds") && <>
      <h4>Model reply in this exchange</h4>
      {reply?.choices.length ? reply.choices.map(choice => <div key={choice.index}>
        {reply.choices.length > 1 && <p>Choice {choice.index}</p>}
        {choice.thinking && <><h4>Thinking text Ollama returned</h4>
          <p>Ollama sent this in <code>{x.protocol === "native" ? "message.thinking" : "reasoning"}</code>, apart from the visible reply. Outpost may
            not show this to its user. The model wrote it before the reply; it is output, not a record of the calculation inside the model.</p>
          <DataText value={choice.thinking} label="Model thinking text" /></>}
        <h4>Visible reply text</h4>
        <DataText value={choice.text} label="Model reply text" />
        {choice.tools.length > 0 && <><h4>Model tool-call fields in order</h4><DataText value={choice.tools} /></>}
      </div>) : <p>No readable model reply in the available preview.</p>}
      {response.data?.truncated ? <p>The byte preview is truncated. Only complete events in this preview can contribute text. Download the exact response bytes to inspect the rest.</p>
        : reply?.incomplete && <p>The preview stops at an incomplete or unreadable event. Earlier complete events are retained. Open the raw response for the exact bytes.</p>}
      {x.state !== "complete" && <p>This exchange is {x.state}. Visible words may be only part of a reply.</p>}
      <Facts rows={[["Reported stop reason", x.stop_reason], ["Terminal model event observed", x.terminal_observed]]} />
    </>}
    {stage === "rounds" && <Measurements x={x} />}
    {stage === "context" && (x.method === "POST" && x.path === "/api/chat"
      ? <ContextView sid={sid} eid={x.id} />
      : <p>The context view reads native Ollama chat requests (POST /api/chat). Choose a generation exchange from the timeline.</p>)}
    {request.data && <BodyDetails data={request.data} kind="request" sid={sid} x={x} />}
    {response.data && <BodyDetails data={response.data} kind="response" sid={sid} x={x} />}
    {x.phase === "turn" && <p>
      {x.protocol === "compatibility" ? "This exchange uses the compatibility format. The exercise reads native Ollama chat bodies. "
        : hasNativePair
          ? "For the terminal exercise, download the full request and response from this same exchange. A truncated preview shows only part of a saved file. "
          : "The terminal exercise needs both complete bodies from one native Ollama chat exchange. A partial capture may hold only part of what was sent or received. "}
      <Link to={guideHref("docs/outpost-recorder.md", "check-one-native-exchange-from-its-saved-bodies")}>
        {hasNativePair ? "Check one native exchange from its saved bodies" : "Practise with the authored native body pair"}
      </Link>
    </p>}
  </section>;
}
