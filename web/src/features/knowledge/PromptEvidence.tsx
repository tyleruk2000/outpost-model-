import { useMemo, useState } from "react";
import { Link } from "react-router";
import { knowledgePath } from "./api";
import { armTitle, codePoints, Developer, inputReachedRuntime, number, searchForInput, short, Table, Text } from "./Teaching";
import type { AnswerArm, ArmName, Level, PromptArm, PromptPreview, SearchReceipt } from "./types";
import { partNumber } from "../../components/partNumbers";

const piecePageSize = 32;
const segmentCopy: Record<string, string> = {
  instructions: "Application instructions", passage: "Reference passage", question: "Question", answer_prefix: "Answer prefix",
};
const segmentMeaning: Record<string, { source: string; why: string }> = {
  instructions: { source: "Model lab’s prompt builder", why: "Asks the model to use references, admit missing information and write source markers. These are requests, not a guarantee it will obey." },
  passage: { source: "A passage chosen from the saved search", why: "Supplies the document’s words for this answer. The model can use them without being trained on them." },
  question: { source: "Your question from the saved search", why: "Tells the model what you want answered. The same question is used in both sides of the comparison." },
  answer_prefix: { source: "Model lab’s prompt builder", why: "Marks where the answer should begin in the assembled text. It is not an answer already supplied by the model." },
};

function SourceSpan({ text, start, cutoff }: { text: string; start: number; cutoff: number }) {
  let offset = start;
  const encoder = new TextEncoder();
  const groups: { state: string; text: string }[] = [];
  for (const character of text) {
    const end = offset + encoder.encode(character).length;
    const state = end <= cutoff ? "omitted" : offset < cutoff ? "partial" : "retained";
    const last = groups.at(-1);
    if (last?.state === state) last.text += character;
    else groups.push({ state, text: character });
    offset = end;
  }
  return groups.map((group, index) => <span key={index} data-window={group.state}>{group.text}</span>);
}

type PromptEvidenceProps = { preview: PromptPreview; level: Level; inspected?: string | undefined;
  search?: SearchReceipt | undefined; results?: AnswerArm[] | undefined; selectedArm?: ArmName | undefined; onArmChange?: (arm: ArmName) => void;
  onInspect?: ((id: string) => void) | undefined };

export function PromptEvidence({ preview, level, inspected, search, results, selectedArm, onArmChange, onInspect }: PromptEvidenceProps) {
  const [active, setArm] = useState<ArmName>();
  const arm = preview.arms.find(item => item.name === (selectedArm ?? active)) ?? preview.arms.at(-1);
  if (!arm) return null;
  return <div className="kb-stack">
    <div className="kb-actions" role="group" aria-label="Input arm">
      {preview.arms.map(item => <button className="button button--small" key={item.name} type="button" data-no-explain="view"
        aria-pressed={item.name === arm.name} onClick={() => (onArmChange ?? setArm)(item.name)}>{armTitle[item.name]}</button>)}
    </div>
    <InputArm key={`${arm.name}/${inspected ?? ""}`} arm={arm} preview={preview} level={level} inspected={inspected} search={searchForInput(preview, search)} results={results} onInspect={onInspect} />
  </div>;
}

function InputArm({ arm, preview, level, inspected, search, results, onInspect }: PromptEvidenceProps & { arm: PromptArm }) {
  const [segment, setSegment] = useState(() => {
    const passage = inspected || arm.first_window_chunk_ids?.[0] || arm.included_chunk_ids[0];
    const index = passage ? arm.segments.findIndex(item => item.chunk_id === passage) :
      arm.segments.findIndex(item => item.kind === "question");
    return Math.max(0, index);
  });
  const [piece, setPiece] = useState<number | null>(null);
  const length = useMemo(() => Array.from(arm.text).length, [arm.text]);
  const byteRanges = useMemo(() => {
    if (!arm.pieces) return [];
    const encoder = new TextEncoder();
    let byte = 0;
    return arm.segments.map(item => {
      const start = byte;
      byte += encoder.encode(codePoints(arm.text, item.start, item.end)).length;
      return { start, end: byte };
    });
  }, [arm.pieces, arm.segments, arm.text]);
  const [page, setPage] = useState(() => {
    const start = byteRanges[segment]?.start;
    return Math.max(0, Math.floor((start === undefined ? 0 :
      arm.pieces?.findIndex(item => item.byte_end > start) ?? 0) / piecePageSize));
  });
  const range = byteRanges[segment];
  const sourceId = arm.segments[segment]?.chunk_id;
  const sourceRank = sourceId && search?.candidates.find(item => item.chunk_id === sourceId)?.rank;
  const confirmed = inputReachedRuntime(results?.find(result => result.name === arm.name));
  const { context } = arm;
  const known = context.input_tokens !== null;
  const visible = context.effective_first_tokens ?? 0;
  const omitted = context.omitted_input_tokens ?? 0;
  const cutoff = omitted ? arm.pieces?.[omitted]?.byte_start ?? byteRanges.at(-1)?.end ?? 0 : 0;
  const firstWindow = arm.first_window_decoded_input ?? (omitted === 0 ? arm.decoded_input : undefined);
  const reserved = context.strict_through_output ? context.output_budget : 0;
  const segmentReadings = useMemo(() => arm.segments.map((_, index) => {
    const span = byteRanges[index];
    if (!span || !arm.pieces || context.input_tokens === null) return null;
    let touching = 0;
    let retained = 0;
    arm.pieces.forEach((token, position) => {
      if (token.byte_start < span.end && token.byte_end > span.start) {
        touching++;
        if (position >= (context.omitted_input_tokens ?? 0)) retained++;
      }
    });
    return { touching, retained: context.omitted_input_tokens === undefined ? null : retained };
  }), [arm.segments, arm.pieces, byteRanges, context.input_tokens, context.omitted_input_tokens]);
  const label = (item: PromptArm["segments"][number]) => item.chunk_id ?
    `Reference [${arm.included_chunk_ids.indexOf(item.chunk_id) + 1}]` : segmentCopy[item.kind] ?? item.kind;
  /** Select one input token and the segment whose bytes it overlaps. */
  const choosePiece = (index: number, item: { byte_start: number; byte_end: number }) => {
    setPiece(index);
    const hit = byteRanges.findIndex(span => item.byte_start < span.end && item.byte_end > span.start);
    if (hit >= 0) setSegment(hit);
  };
  const chooseSegment = (index: number) => {
    setSegment(index);
    setPiece(null);
    const target = byteRanges[index];
    const first = target && arm.pieces?.findIndex(item => item.byte_end > target.start);
    if (first != null && first >= 0) setPage(Math.floor(first / piecePageSize));
  };
  return <div className="kb-stack">
    <h3>{confirmed ? "Exact model input" : "Model input preview"} · {armTitle[arm.name]}</h3>
    {confirmed ? <p>Choose a segment to see where its text came from and which parts fit in the model’s first input.</p> :
      <p>{results === undefined ? "Previewing prepares the input without generating a reply." :
        "The saved attempt does not confirm that this input reached the model."} Choose a segment to see its source.</p>}
    <div className="kb-actions" role="group" aria-label="Input segments">
      {arm.segments.map((item, index) => <button type="button" key={index} className="button button--small kb-segment-control" data-kind={item.kind} data-no-explain="selection"
        aria-pressed={index === segment} onClick={() => chooseSegment(index)}>{label(item)}</button>)}
    </div>
    <svg viewBox="0 0 100 10" preserveAspectRatio="none" role="img" className="kb-span-map"
      aria-label={`Assembled source segments by character count, ${length} characters`}>
      {arm.segments.map((item, index) => <rect key={index} x={100 * item.start / (length || 1)} y="1" height="8"
        width={100 * (item.end - item.start) / (length || 1)} data-kind={item.kind}
        className={index === segment ? "kb-seg-band-selected" : "kb-seg-band"} />)}
    </svg>
    <p className="section__note">Each coloured band is one source segment; its width shows its share of the assembled characters, not its importance or token count.
      Choose a named segment above to follow it into the text and numerical evidence.</p>
    {arm.segments[segment] && <section className="kb-budget" aria-label="Selected input segment">
      <h4>{label(arm.segments[segment])}</h4>
      <p><strong>Where it came from.</strong> {segmentMeaning[arm.segments[segment].kind]?.source ?? "Source description unavailable in this reader"}.</p>
      {sourceId && <p>{sourceRank == null ? "Saved search rank unavailable" : `Rank ${sourceRank} in the saved search`} · Passage <code>{short(sourceId)}</code></p>}
      <p><strong>Why it is here.</strong> {segmentMeaning[arm.segments[segment].kind]?.why ?? "Inspect the saved segment and submitted input below."}</p>
      <dl className="kb-stats" aria-label="Selected segment counts">
        <div><dt>Characters</dt><dd>{arm.segments[segment].end - arm.segments[segment].start}</dd></div>
        <div><dt>Tokens touching it</dt><dd>{segmentReadings[segment]?.touching ?? "Unavailable"}</dd></div>
        <div><dt>In first window</dt><dd>{segmentReadings[segment]?.retained ?? "Unavailable"}</dd></div>
      </dl>
      <Text label="Selected segment text">{codePoints(arm.text, arm.segments[segment].start, arm.segments[segment].end)}</Text>
      {sourceId && <div>{onInspect ? <button type="button" className="button button--small" data-no-explain="navigation" onClick={() => onInspect(sourceId)}>
        Inspect this passage in search
      </button> : <Link to={knowledgePath("searches", preview.search_id)}>Open the original saved search</Link>}</div>}
    </section>}
    {!known && <p className="section__note">This character table describes the text before it is arranged into Ollama message roles.
      For example, the system message omits the instructions’ trailing newline. The exact messages below use those roles;
      Ollama’s later template and token counts are unavailable here.</p>}
    <div className="kb-input-origins"><Table label="Where this model input comes from" headings={["Segment", "Source", "Characters", "Tokens touching it", "In first window"]}>
      {arm.segments.map((item, index) => <tr key={index} data-selected={index === segment}>
        <th scope="row">{label(item)}</th><td>{segmentMeaning[item.kind]?.source ?? "Unavailable"}</td>
        <td>{item.end - item.start}</td><td>{segmentReadings[index]?.touching ?? "Unavailable"}</td>
        <td>{segmentReadings[index]?.retained ?? "Unavailable"}</td>
      </tr>)}
    </Table></div>
    <p className="section__note">A token crossing a segment boundary is counted in both rows. Do not add these rows to obtain the total;
      the input count below counts each token once. “In first window” counts touching tokens retained for the first prediction.
      Characters count Unicode code points, including spaces and labels. Missing token spans mean unavailable counts.</p>
    <details className="kb-details"><summary>What is absent, what changes, and what does this cost?</summary>
      <p>No earlier conversation or callable tools are added by this Knowledge-base experiment. It uses one saved question,
        application instructions and, for RAG, selected passages. Other applications may also supply conversation history,
        tool descriptions and tool results; those would consume context space too.</p>
      <p>The submitted text occupies temporary context, not permanent learned weights. Retaining more tokens takes more window space
        and can require more model work; the exact time depends on the model and runtime. A prediction can only use passage tokens that fit in its window.</p>
      <p>An application can save notes or conversation on disk and choose to send them again. That stored history only reaches the model
        when included in its input. A key-value cache is different: it reuses attention calculations while generating, without teaching new weights.</p>
      <p>Generation runs on your local machine or its configured local Ollama service. Electricity use and a monetary cost are not measured.
        After generation, Answers shows the timings and token counts actually recorded, with their measurement scope. No cost estimate is implied by these bars.</p>
      <div className="kb-actions"><Link to="/chat">Inspect conversation context in Chat</Link>
        <Link to="/recorder">Inspect recorded Outpost requests</Link>
        <Link to="/guides/concepts-context#follow-one-question-through-saved-inputs">Follow one question through saved inputs</Link></div>
    </details>
    {known ? <><p className="section__note">This is the assembled source text, before tokenisation and the context window.
      Struck-through text is outside the first window. A dotted underline marks a character whose bytes straddle its boundary.</p>
    <Text label={`Assembled source text for ${armTitle[arm.name]}`}>
      {arm.segments.map((item, index) => <span key={index} className="kb-segment-text" data-kind={item.kind} data-selected={index === segment}>
        <SourceSpan text={codePoints(arm.text, item.start, item.end)} start={byteRanges[index]?.start ?? 0} cutoff={cutoff} /></span>)}
    </Text>
    <section className="kb-budget" aria-label="First input window">
      <h4>{confirmed ? "What the model receives first" : "Prepared first input window"}</h4>
      <p>{omitted} tokens from the beginning are outside the first window. {confirmed ?
        `The remaining ${visible} token IDs enter the model to predict the first new token.` :
        `The remaining ${visible} token IDs would be used for the first prediction.`}</p>
      {firstWindow !== undefined ? <Text label="Decoded first input window">{firstWindow}</Text> :
        <p>This older receipt did not save the decoded first window. Inspect its saved token IDs below.</p>}
      <p className="section__note">The text above decodes those IDs for you to read. An unknown character becomes an unknown token;
        a byte sequence cut through a character can decode as �. The original source text is kept above, but it is not all necessarily represented in these IDs.</p>
      <details className="kb-details"><summary>Exact first-window token IDs</summary><Text label="First-window token IDs">{arm.ids?.slice(omitted).join(", ")}</Text></details>
    </section>
    </> : <><p className="section__note">{confirmed ? "These are the exact messages sent to Ollama." : "These are the exact messages prepared for Ollama."}</p>
      <Text label={`Assembled text for ${armTitle[arm.name]}`}>
        {arm.segments.map((item, index) => <span key={index} className="kb-segment-text" data-kind={item.kind} data-selected={index === segment}>
          {codePoints(arm.text, item.start, item.end)}</span>)}
      </Text>
      <div className="kb-stack" aria-label={confirmed ? "Messages submitted to Ollama" : "Messages prepared for Ollama"}>
        {arm.messages.map((message, index) => <div key={index}><h4>{message.role} message</h4><Text>{message.content}</Text></div>)}
      </div>
      {arm.payload && <details className="kb-details"><summary>Exact Ollama messages and options</summary><Text>{JSON.stringify(arm.payload, null, 2)}</Text></details>}
    </>}
    <div className="kb-budget">
      <h4>{known ? "Saved model context capacity" : "Configured Ollama context"}</h4>
      {known ? <>
        <svg viewBox="0 0 100 12" className="kb-span-map" role="img" preserveAspectRatio="none"
          aria-label={`${visible} first-window input tokens, ${reserved} reserved for output, capacity ${context.capacity}`}>
          <rect width="100" height="12" rx="2" className="kb-map-track" />
          <rect width={100 * visible / context.capacity} height="12" className="kb-map-active" />
          <rect x={100 * visible / context.capacity} width={100 * reserved / context.capacity} height="12" className="kb-map-output" />
        </svg>
        <dl className="kb-stats"><div><dt>Capacity</dt><dd>{context.capacity} tokens</dd></div>
          <div><dt>Input</dt><dd>{context.input_tokens} tokens</dd></div>
          <div><dt>First window</dt><dd>{visible} tokens</dd></div>
          <div><dt>Output budget</dt><dd>{context.output_budget} tokens</dd></div></dl>
        <p className="section__note">{context.omitted_input_tokens ?? 0} input tokens outside the first window · {context.unknown_tokens ?? 0} unknown tokens.
          {context.strict_through_output ? " The chosen input fits through the whole output budget." :
            " The lab keeps the newest tokens when the window fills. More of the original beginning may drop as generation advances."}</p>
      </> : <><p>{context.capacity} configured context tokens · {context.output_budget} requested new tokens</p>
        <p className="section__note">Context fit is unverified. Ollama applies its own template and tokeniser. Its internal input IDs and token count are unavailable here.</p></>}
    </div>
    {!!arm.omitted_chunks.length && <div className="note"><strong>Passages left out of the input</strong>
      <ul>{arm.omitted_chunks.map(item => <li key={item.chunk_id}>Passage <code>{short(item.chunk_id)}</code> · {item.reason === "context_budget" ? "Context budget" : item.reason}</li>)}</ul>
    </div>}
    {!!arm.passage_windows?.length && <Table label="Passage visibility in the first input window"
      headings={["Passage", "Start token", "End token (excluded)", "First window"]}>
      {arm.passage_windows.map(item => <tr key={item.chunk_id}><th scope="row">[{arm.included_chunk_ids.indexOf(item.chunk_id) + 1}] <code>{short(item.chunk_id)}</code></th>
        <td>{item.token_start}</td><td>{item.token_end}</td><td>{item.first_window === "full" ? "Fully visible" : item.first_window === "partial" ? "Partly visible" : "Outside window"}</td></tr>)}
    </Table>}
    {level !== "Beginner" && !!arm.pieces?.length && <div className="kb-stack">
      <p className="section__note">Text segments use character offsets. Token pieces use UTF-8 byte offsets and can cross segment boundaries.</p>
      <div className="kb-piece-list" role="group" aria-label="Exact input token pieces">
        {arm.pieces.slice(page * piecePageSize, (page + 1) * piecePageSize).map((item, i) => {
          const index = i + page * piecePageSize;
          const inSegment = range && item.byte_start < range.end && item.byte_end > range.start;
          return <button key={index} type="button" className="button button--small kb-piece" data-in-range={Boolean(inSegment)} data-no-explain="selection"
            aria-pressed={piece === index} aria-label={`Input token ${partNumber(index)}, ID ${item.id}`} onClick={() => choosePiece(index, item)}><code>{JSON.stringify(item.text)}</code><small>{item.id}</small></button>;
        })}
      </div>
      <div className="kb-actions"><button type="button" className="button button--small" data-no-explain="paging" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous tokens</button>
        <span>{page * piecePageSize + 1}–{Math.min((page + 1) * piecePageSize, arm.pieces.length)} of {arm.pieces.length}</span>
        <button type="button" className="button button--small" data-no-explain="paging" disabled={(page + 1) * piecePageSize >= arm.pieces.length} onClick={() => setPage(page + 1)}>Next tokens</button></div>
      <Table label="Exact token pieces and byte spans" headings={["Position", "ID", "Piece", "Byte start", "Byte end", "Kind", "First window"]}>
        {arm.pieces.slice(page * piecePageSize, (page + 1) * piecePageSize).map((item, i) => {
          const index = i + page * piecePageSize;
          return <tr key={index} data-selected={piece === index}><th scope="row">{index + 1}</th>
            <td>{item.id}</td><td><code>{JSON.stringify(item.text)}</code></td><td>{item.byte_start}</td><td>{item.byte_end}</td><td>{item.kind}</td><td>{index < omitted ? "Outside window" : "Retained"}</td></tr>;
        })}
      </Table>
      <details className="kb-details"><summary>All encoded IDs and decoded text</summary>
        <Text label="All encoded IDs">{arm.ids?.join(", ")}</Text><Text label="Decoded model input">{arm.decoded_input}</Text>
      </details>
    </div>}
    {level === "Developer" && <Developer label="Exact input evidence and model metadata" source="server/modellab/knowledge/workflow.py"
      value={{ digest: preview.digest, model: preview.model, identity: preview.identity, settings: preview.generation,
        context, payload: arm.payload, segments: arm.segments, input_tokens: number(context.input_tokens) }} />}
  </div>;
}
