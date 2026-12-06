import { useId, useLayoutEffect, useRef, type ReactNode } from "react";
import { formatCount, formatProbability } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import { exactText } from "../../components/TokenStrip";
import type { RecordedChatPoint } from "./chatHandoff";
import { RecordedDraw } from "./RecordedDraw";
import { OriginalReplyText } from "./OriginalReplyText";
import { InferenceMeasurements } from "./InferenceMeasurements";
import "./ReplyWalkthrough.css";
import "./RecordedChatEvidence.css";
import { countNumber } from "../../components/partNumbers";

function recordedNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function measured(value: number | undefined) {
  return recordedNumber(value) ? String(value) : "Unavailable";
}

export function RecordedChatEvidence({ point, actions, children, historical = false, imported = false }: {
  point: RecordedChatPoint;
  actions: ReactNode;
  children?: ReactNode;
  historical?: boolean;
  imported?: boolean;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  const title = useId();
  useLayoutEffect(() => {
    if (!historical) heading.current?.focus();
  }, [historical]);
  const { event, generation, window } = point;
  const draw = event.sampling_evidence;
  const forced = generation?.forced?.[event.index];
  const first = window?.first ?? 0;
  const ids = window?.ids ?? [];
  const leading = ids.length > 6 ? ids.slice(-6) : ids;
  const settings = [
    recordedNumber(generation?.seed) ? "Seed " + generation.seed : null,
    recordedNumber(generation?.temperature) ? "Temperature " + generation.temperature : null,
    generation?.top_k === null ? "Top-k off" : recordedNumber(generation?.top_k) ? "Top-k " + generation.top_k : null,
    recordedNumber(generation?.max_new_tokens) ? "Limit " + generation.max_new_tokens + " tokens" : null,
  ].filter(Boolean);
  const cache = [
    typeof generation?.use_cache === "boolean" ? (generation.use_cache ? "Cache requested" : "Cache off") : null,
    recordedNumber(event.computed_positions) ? event.computed_positions + " positions calculated" : null,
    recordedNumber(event.reused_positions) ? event.reused_positions + " positions reused" : null,
  ].filter(Boolean);
  return <section className="section recorded-chat" aria-labelledby={title}>
    <div className="recorded-chat__header">
      <div>
        <h2 className="section__title" id={title} tabIndex={-1} ref={heading}>{imported ? "Imported reply record" : "Recorded reply"}</h2>
        <p>Reply {formatCount(point.replyNumber)} · token {countNumber(event.index)}</p>
        <p className="recorded-chat__piece"><code>{exactText(event.token.text)}</code> · ID {event.token.id}</p>
      </div>
      <div className="recorded-chat__actions">{actions}</div>
    </div>
    <p>{imported ? "This file supplies the choice and transcript. Its contents have no server authentication. A new calculation requires matching local saved weights." : <>Chat recorded this choice as it wrote the reply. {historical
      ? "The conversation below is kept for reading in this tab."
      : "A new calculation uses the same input IDs and checked saved weights on the CPU without the cache. Its rounding can differ."}</>}</p>
    <OriginalReplyText message={point.originalMessage} prompt={point.prompt} reply={point.replyText} status={point.replyStatus}
      canonical={point.canonicalPrefix} imported={imported} />
    {children}
    <InferenceMeasurements value={point.measurement} imported={imported} />
    {!children && <>
    <ol className="recorded-chat__path" aria-label="From retained context to the appended piece">
      <li><h3>Read the retained IDs</h3>
        {window ? <>
          <p>{formatCount(ids.length)} of {formatCount(window.total)} input tokens fit in the window.</p>
          <div className="recorded-chat__window" aria-label="End of the recorded input window">
            {first > 0 && <span className="recorded-chat__dropped">{formatCount(first)} earlier tokens outside the window</span>}
            {ids.length > leading.length && <span aria-hidden="true">…</span>}
            {leading.map((id, index) => <code key={index}>{id}</code>)}
          </div>
        </> : <p>The stream did not retain the exact input IDs for this choice.</p>}
      </li>
      <li><h3>Use the saved weights</h3>
        {generation?.run_id && recordedNumber(generation.step) ? <p>Run {generation.run_id} · saved step {generation.step}</p>
          : <p>The stream did not identify the saved weights.</p>}
        <p>{event.cache_used === false ? "This choice ran without the cache."
          : event.cache_used === true ? recordedNumber(event.reused_positions)
            ? "Reused " + formatCount(event.reused_positions) + " input positions from the cache."
            : "This choice used the cache. The reuse count is unavailable."
            : "Cache use for this choice is unavailable."}</p>
      </li>
      <li><h3>Score the possibilities</h3>
        {draw && Number.isFinite(draw.base_prob) && Number.isFinite(draw.prob)
          ? <p>For this piece, chance before sampling settings {formatProbability(draw.base_prob)} · after settings {formatProbability(draw.prob)}.</p>
          : <p>Full-precision chances for this piece are unavailable.</p>}
        <p>These chances describe the model’s choice of a text piece.</p>
      </li>
      <li><h3>Choose and append</h3>
        <p>{imported ? "The file lists" : "Chat chose"} <code>{exactText(event.token.text)}</code>, ID {event.token.id}. The new piece can enter only the next choice’s input.</p>
        {point.stopReason === "newline" && event.token.text.includes("\n") && <p>This new line ended the reply.</p>}
      </li>
    </ol>
    <details>
      <summary>Raw recorded choice and input</summary>
      {point.revision ? <p>{imported ? "Saved revision claimed by the file" : "Exact saved revision"} <code>{point.revision}</code>.</p>
        : <p>An exact compatible saved revision is unavailable.</p>}
      {settings.length > 0 && <p>{settings.join(" · ")}.</p>}
      {cache.length > 0 && <p>{cache.join(" · ")}.</p>}
      {recordedNumber(forced) && <p>Requested forced choice for this position, ID {forced}.</p>}
      {recordedNumber(event.ms) && <p>Recorded time for this choice {event.ms} ms.</p>}
      {window && <>
        <p>Zero-based input range [{window.first}, {window.total}). The last retained position is {ids.length - 1} in the window.</p>
        <pre aria-label="Exact retained input IDs">{ids.join(" ")}</pre>
      </>}
      <RecordedDraw step={event} />
      {draw && <p>Recorded score {measured(draw.logit)} · chance before settings {measured(draw.base_prob)} · chance after settings {measured(draw.prob)}.</p>}
      {event.candidates.length > 0 && <TableScroll label={imported ? "Candidates from the imported file" : "Candidates as sent by Chat"}>
        <table className="data-table">
          <caption>{imported ? "Candidates listed in the imported file" : "Candidates as sent by Chat, with rounded scores and chances"}</caption>
          <thead><tr><th scope="col">ID</th><th scope="col">Piece</th><th scope="col">Score</th><th scope="col">Chance after settings</th></tr></thead>
          <tbody>{event.candidates.map(candidate => <tr key={candidate.id}>
            <td>{candidate.id}</td><td><code>{exactText(candidate.text)}</code></td><td>{measured(candidate.logit)}</td><td>{measured(candidate.prob)}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>}
    </details>
    </>}
  </section>;
}
