import { useState, type ReactNode } from "react";
import { formatCount, formatProbability } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import { exactText } from "../../components/TokenStrip";
import { recordedWindow, type RecordedChatPoint } from "./chatHandoff";
import type { Reply } from "./conversation";
import { RecordedDraw } from "./RecordedDraw";
import { countNumber } from "../../components/partNumbers";

export const playbackPhases = [
  { label: "Input", title: "Read the retained input" },
  { label: "Lookup", title: "Look up the input pieces" },
  { label: "Layers and cache", title: "Run the model’s layers" },
  { label: "Scores and chances", title: "Turn scores into chances" },
  { label: "Draw", title: "Replay the recorded draw" },
  { label: "Append", title: "Append the chosen ID" },
  { label: "Next decision", title: "Pass the input to the next decision" },
] as const;

const inputPageSize = 128;

function ExactTable({ label, headers, children }: { label: string; headers: string[]; children: ReactNode }) {
  return <TableScroll label={label}>
    <table className="data-table">
      <caption className="visually-hidden">{label}</caption>
      <thead><tr>{headers.map(header => <th key={header} scope="col">{header}</th>)}</tr></thead>
      <tbody>{children}</tbody>
    </table>
  </TableScroll>;
}

function IdStrip({ ids, label }: { ids: readonly number[]; label: string }) {
  const first = Math.max(0, ids.length - 8);
  return <div className="reply-playback__ids" role="group" aria-label={label}>
    {first > 0 && <span aria-hidden="true">…</span>}
    {ids.slice(first).map((id, position) => <code key={position}>{id}</code>)}
  </div>;
}

function InputEvidence({ point, reply }: { point: RecordedChatPoint; reply: Reply }) {
  const input = point.window;
  const [open, setOpen] = useState(false);
  const [page, setPage] = useState(0);
  const first = page * inputPageSize;
  const end = Math.min(first + inputPageSize, input?.ids.length ?? 0);
  return <>
    <p>The model reads the formatted prompt and any pieces generated so far. Its finite window lets only the most recent IDs affect this choice.</p>
    {input ? <>
      <p><strong>{formatCount(input.ids.length)} retained</strong> · {formatCount(input.first)} earlier positions outside the window</p>
      <IdStrip ids={input.ids} label="End of the recorded input window" />
      <details onToggle={event => setOpen(event.currentTarget.open)}><summary>Exact retained input IDs</summary>
        {open && <>
          <p>Positions count from zero. The final position is where the model predicts the next piece.</p>
          <ExactTable label="Exact retained input IDs" headers={["Position in input", "Position in window", "ID", "Source"]}>
            {input.ids.slice(first, end).map((id, offset) => {
              const position = first + offset;
              return <tr key={position}><td>{input.first + position}</td><td>{position}</td>
                <td>{id}</td><td>{input.first + position < (reply.promptIds?.length ?? 0) ? "Formatted prompt" : "Earlier reply piece"}</td></tr>;
            })}
          </ExactTable>
          {input.ids.length > inputPageSize && <div className="reply-playback__controls">
            <button type="button" className="button button--small" data-no-explain="paging" disabled={!page} onClick={() => setPage(page - 1)}>Previous input rows</button>
            <p role="status">Rows {countNumber(first)}–{formatCount(end)} of {formatCount(input.ids.length)}</p>
            <button type="button" className="button button--small" data-no-explain="paging" disabled={end === input.ids.length} onClick={() => setPage(page + 1)}>Next input rows</button>
          </div>}
        </>}
      </details>
    </> : <p>The exact input IDs are unavailable for this choice.</p>}
  </>;
}

function LookupEvidence({ point, native }: { point: RecordedChatPoint; native: boolean }) {
  const id = point.window?.ids.at(-1);
  if (!native) return <>
    {id === undefined ? <p>The last input ID is unavailable.</p> : <p><strong>Last input ID {id}</strong></p>}
    <p>This record gives no verified lookup method.</p>
  </>;
  return <>
    <p>The native GPT uses each vocabulary ID to select a row of learned numbers. The rows give the layers something to calculate with.</p>
    {id === undefined ? <p>The last input ID is unavailable.</p> : <div className="reply-playback__flow">
      <strong>Last input ID {id}</strong><span aria-hidden="true">→</span><strong>Token embedding row {id}</strong>
    </div>}
    <p>The receipt gives input IDs. Use the calculation below to read the matching saved row and any position values.</p>
  </>;
}

function LayerEvidence({ point, native }: { point: RecordedChatPoint; native: boolean }) {
  const { cache_used, computed_positions, reused_positions, ms } = point.event;
  const hasCounts = Number.isFinite(computed_positions) && Number.isFinite(reused_positions);
  const total = computed_positions + reused_positions;
  return <>
    {native ? <>
      <p>Attention combines information across the input. The layers pass the resulting numbers forward so the model can score every possible next piece.</p>
      <p>Where this step can use the key-value cache, the model reuses saved attention keys and values for earlier positions.</p>
    </> : <p>The record may give work counters. The model’s layer calculation is unavailable from these counters.</p>}
    {hasCounts ? <>
      <div className="reply-playback__work" aria-hidden="true">
        {total > 0 && <><span style={{ inlineSize: `${100 * computed_positions / total}%` }} />
          <span style={{ inlineSize: `${100 * reused_positions / total}%` }} /></>}
      </div>
      <p className="reply-playback__work-labels"><strong>{computed_positions} positions calculated</strong><strong>{reused_positions} positions reused</strong></p>
    </> : <p>Counts for the original layer calculation are unavailable.</p>}
    <details><summary>Exact recorded work</summary>
      <ExactTable label="Exact recorded work" headers={["Measurement", "Recorded value"]}>
        <tr><th scope="row">Cache path used</th><td>{typeof cache_used === "boolean" ? cache_used ? "Yes" : "No" : "Unavailable"}</td></tr>
        <tr><th scope="row">Positions calculated</th><td>{numberText(computed_positions)}</td></tr>
        <tr><th scope="row">Positions reused</th><td>{numberText(reused_positions)}</td></tr>
        <tr><th scope="row">Original step time in ms</th><td>{numberText(ms)}</td></tr>
      </ExactTable>
    </details>
    {native && <p>These records describe the work done during the reply. A fresh calculation uses the retained IDs and saved weights without the original cache.</p>}
  </>;
}

function numberText(value: number | undefined) {
  return value !== undefined && Number.isFinite(value) ? String(value) : "Unavailable";
}

function isChance(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

function ChanceBar({ label, chance, before = false }: { label: string; chance: number; before?: boolean }) {
  return <div className="reply-playback__chance" data-before={before || undefined}>
    <span>{label}</span><span className="reply-path__track" aria-hidden="true"><i style={{ inlineSize: `${100 * chance}%` }} /></span>
    <strong>{formatProbability(chance)}</strong>
  </div>;
}

function ScoreEvidence({ point, native }: { point: RecordedChatPoint; native: boolean }) {
  const { event, generation } = point;
  const draw = event.sampling_evidence;
  const candidates = event.candidates;
  return <>
    {native ? <p>The model assigns a raw score to every vocabulary ID. The sampler can sharpen or flatten the chances with temperature and drop lower-scoring IDs with top-k.</p>
      : <p>These are the candidate values supplied with the choice.</p>}
    {Number.isFinite(generation?.temperature) && <p>Recorded temperature {generation?.temperature} · {generation?.top_k
      ? `keep the top ${generation.top_k}` : "keep all candidates"}.</p>}
    <div className="reply-playback__odds">
      <figure><figcaption>Chosen ID {event.token.id}</figcaption>
        {isChance(draw?.base_prob) && <ChanceBar label="Before settings" chance={draw.base_prob} before />}
        {isChance(draw?.prob) && <ChanceBar label="After settings" chance={draw.prob} />}
        {(!isChance(draw?.base_prob) || !isChance(draw?.prob)) && <p>Full-precision chances for this ID are unavailable.</p>}
      </figure>
      <figure><figcaption>Leading recorded candidates after settings</figcaption>
        {candidates.slice(0, 5).map((candidate, index) => isChance(candidate.prob) && <ChanceBar key={index}
          label={`ID ${candidate.id}${candidate.id === event.token.id ? " · chosen" : ""}`} chance={candidate.prob} />)}
        {candidates.length === 0 && <p>Candidate chances are unavailable.</p>}
      </figure>
      <figure><figcaption>All IDs outside the candidate list</figcaption>
        {isChance(draw?.base_omitted_mass) && <ChanceBar label="Before settings" chance={draw.base_omitted_mass} before />}
        {isChance(draw?.omitted_mass) && <ChanceBar label="After settings" chance={draw.omitted_mass} />}
        {(!isChance(draw?.base_omitted_mass) || !isChance(draw?.omitted_mass)) && <p>Some or all of these chances are unavailable in this record.</p>}
      </figure>
    </div>
    <p>{native ? "Each bar uses a 0–100% scale over the full vocabulary. The candidate scores and chances were rounded in the stream."
      : "Each bar uses a 0–100% scale. The table shows the stored candidate values."} The recorded candidate list has {formatCount(candidates.length)} IDs.</p>
    <details><summary>Exact recorded candidate values</summary>
      <ExactTable label="Recorded candidate scores and chances" headers={["Candidate", "Piece", "Raw score", "Chance before settings", "Chance after settings"]}>
        {candidates.map((candidate, index) => <tr key={index}><th scope="row">ID {candidate.id}{candidate.id === event.token.id && " · chosen"}</th>
          <td><code>{exactText(candidate.text)}</code></td><td>{numberText(candidate.logit)}</td><td>—</td><td>{numberText(candidate.prob)}</td></tr>)}
        <tr><th scope="row">Outside the candidate list</th><td>—</td><td>—</td>
          <td>{numberText(draw?.base_omitted_mass)}</td><td>{numberText(draw?.omitted_mass)}</td></tr>
      </ExactTable>
      <p>When recorded, the last row gives the share for all remaining IDs together. The chosen ID’s individual chance before settings appears below when available.</p>
      {draw && <ExactTable label="Exact recorded values for the chosen ID" headers={["Chosen ID", "Raw score", "Chance before settings", "Chance after settings"]}>
        <tr><th scope="row">{event.token.id}</th><td>{numberText(draw.logit)}</td><td>{numberText(draw.base_prob)}</td><td>{numberText(draw.prob)}</td></tr>
      </ExactTable>}
    </details>
  </>;
}

function AppendEvidence({ point, imported }: { point: RecordedChatPoint; imported: boolean }) {
  const { event } = point;
  return <>
    <p>The chosen ID is added to the sequence so a later decision can read it.</p>
    <div className="reply-playback__flow"><strong>Chosen ID {event.token.id}</strong><span aria-hidden="true">→</span><strong><code>{exactText(event.token.text)}</code> as one piece</strong></div>
    {event.reply_prefix !== undefined ? <>
      <p>{imported ? "Cumulative reply text supplied by the file" : "Reply text decoded by the server at this step"}</p>
      <pre aria-label="Recorded reply prefix">{event.reply_prefix}</pre>
      {event.reply_prefix === "" && <p>The decoded prefix was empty.</p>}
    </> : <p>A cumulative decode is unavailable for this step. The original displayed reply is above.</p>}
  </>;
}

function NextEvidence({ point, reply }: { point: RecordedChatPoint; reply: Reply }) {
  const next = reply.steps[point.event.index + 1];
  if (!next) return <p>{point.replyStatus === "stopped" ? "You stopped this reply after this piece."
    : point.replyStatus === "failed" ? "The stream failed after this recorded piece."
      : point.stopReason === "newline" ? "A new line ended the reply."
        : point.stopReason === "token_limit" ? "The reply reached its token limit." : "There is no later recorded decision."}</p>;
  const input = recordedWindow(reply, next.index);
  return <>
    {input ? <>
      <p>ID {point.event.token.id} is now the last input. The next decision uses it and the earlier IDs that still fit.</p>
      <IdStrip ids={input.ids} label="End of the next recorded input window" />
    </> : <p>The next choice is recorded. Its exact input window is unavailable.</p>}
  </>;
}

export function ReplyPlaybackEvidence({ phase, point, reply, imported, native }: {
  phase: number; point: RecordedChatPoint; reply: Reply; imported: boolean; native: boolean;
}) {
  switch (phase) {
    case 0: return <InputEvidence point={point} reply={reply} />;
    case 1: return <LookupEvidence point={point} native={native} />;
    case 2: return <LayerEvidence point={point} native={native} />;
    case 3: return <ScoreEvidence point={point} native={native} />;
    case 4: return <>{native && <p>The sampler uses the adjusted chances to give each ID a share of a line, then draws one point on it. This replays where the original point landed.</p>}
      <RecordedDraw step={point.event} showChances={false} explainOrder={native} /></>;
    case 5: return <AppendEvidence point={point} imported={imported} />;
    case 6: return <NextEvidence point={point} reply={reply} />;
    default: return null;
  }
}
