import { VisualReading } from "../../components/VisualReading";
import { useId, useMemo, useState, type Ref } from "react";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { Empty } from "../../components/StateViews";
import { MiniLMEvidenceView } from "./MiniLMEvidence";
import { PassageSpan } from "./Preparation";
import { Projection } from "./Projection";
import { codePoints, Developer, number, recordName, RetrievalTitle, short, splitTitle, Table, Text } from "./Teaching";
import type { Candidate, Encoding, Level, SearchReceipt, SearchTimings, Snapshot } from "./types";

const noMatches = {
  empty_query: "The search found no usable content in this question.",
  no_matching_terms: "No indexed passage contains a matching word.",
  invalid_query: "The encoder did not produce a usable question vector.",
  no_valid_chunks: "The encoder did not produce a usable vector for any passage.",
};
const reasonLabel = { no_matching_terms: "No matching words", invalid_query: "Invalid question vector", invalid_chunk: "Invalid passage vector" };
const pageSize = 15;
type Props = { search: SearchReceipt; snapshot?: Snapshot | undefined; level: Level;
  chosen: string[]; onChoose?: ((ids: string[]) => void) | undefined;
  inspected: string; passageHeading?: Ref<HTMLHeadingElement> | undefined; onInspect: (id: string) => void; disabled?: boolean };

function SignedBar({ value, scale }: { value: number; scale: number }) {
  const percent = Math.min(50, 50 * Math.abs(value) / (scale || 1));
  return <svg className="kb-score-bar" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
    <rect width="100" height="10" rx="2" className="kb-map-track" />
    <rect x={value < 0 ? 50 - percent : 50} y="2" width={percent} height="6"
      className={value < 0 ? "kb-bar-negative" : "kb-map-active"} />
    <path d="M 50 0 V 10" className="kb-bar-axis" />
  </svg>;
}

function BM25({ search, candidate }: { search: SearchReceipt; candidate: Candidate }) {
  if (search.retrieval.kind !== "bm25" || !candidate.bm25) return null;
  const { k1, b, average_chunk_length: average } = search.retrieval;
  const evidence = candidate.bm25;
  const byIndex = new Map(evidence.term_counts.map(([index, count], row) => [index, { count, contribution: evidence.term_scores[row] ?? 0 }]));
  const maximum = Math.max(0, ...evidence.term_scores);
  return <div className="kb-stack">
    <p>Rare matching words count for more. Repetition helps less with each occurrence, and longer passages are adjusted by their word count. Related words such as synonyms can be missed.</p>
    <p className="section__note">{evidence.chunk_length} normalised words in this passage · Average {average} · Length correction {number(evidence.length_correction)} · <code>k1 = {k1}, b = {b}</code></p>
    <Table label="BM25 term contributions" headings={["Query term", "Count in question", "Passages with term", "IDF", "Count in passage", "Contribution"]}>
      {search.query_terms.map((term, index) => {
        const measure = byIndex.get(index);
        return <tr key={term.term}><th scope="row">{term.term}</th><td>{term.query_count}</td><td>{term.document_frequency}</td>
          <td>{term.idf}</td><td>{measure?.count ?? 0}</td><td><SignedBar value={measure?.contribution ?? 0} scale={maximum} />
            {measure?.contribution ?? 0}</td></tr>;
      })}
    </Table>
    <p className="num">Sum of matching contributions = {number(candidate.score)}</p>
    <details className="kb-details"><summary>Word score formula</summary>
      <p>For each distinct query word, multiply IDF by <code>count × (k1 + 1) ÷ (count + length correction)</code>. The length correction is <code>k1 × (1 − b + b × passage length ÷ average length)</code>. IDF is <code>ln(1 + (N − n + 0.5) ÷ (n + 0.5))</code>, where N is the number of indexed passages and n is the number of those passages that contain the word. The lab adds the contributions and breaks equal positive scores by chunk ID.</p>
    </details>
  </div>;
}

function EncodedInput({ label, encoding, full }: { label: string; encoding: Encoding; full?: string | undefined }) {
  return <div className="kb-stack"><h4>{label}</h4>
    <Text><mark className="kb-mark">{encoding.encoded_prefix}</mark>
      {full && encoding.omitted_count > 0 && <span className="kb-omitted-text">{codePoints(full, encoding.original_count - encoding.omitted_count)}</span>}</Text>
    <p className="section__note">{encoding.original_count - encoding.omitted_count} characters read · {encoding.omitted_count} omitted
      {encoding.invalid_reason && ` · ${encoding.invalid_reason === "empty" ? "Empty input" : "Vector norm too close to zero"}`}</p>
    <p className="kb-id-list"><strong>Token IDs</strong> {encoding.token_ids.join(", ") || "None"}</p>
    <p className="kb-id-list"><strong>Unknown token positions (from zero)</strong> {encoding.unknown_positions.join(", ") || "None"}</p>
  </div>;
}

function Dense({ search, candidate, text }: { search: SearchReceipt; candidate: Candidate; text?: string | undefined }) {
  const [index, setIndex] = useState(0);
  const query = search.encoded_query;
  const dense = candidate.dense;
  if (!dense) return null;
  const passage = dense.encoding;
  const coordinates = passage.coordinates.map((other, i) => ({ value: query?.coordinates[i], other, product: dense.coordinate_products?.[i] }));
  const max = Math.max(0, ...(query?.coordinates ?? []).map(Math.abs), ...passage.coordinates.map(Math.abs));
  return <div className="kb-stack">
    <p>The scratch embedding model reads up to 64 Unicode characters and returns 32 numbers. It learned during an earlier run. The answer model is separate. Cosine measures vector alignment from −1 to 1. Read the retrieved text to see whether it supports the question.</p>
    <div className="kb-two">
      {query ? <EncodedInput label="Question prefix" encoding={query} full={search.question} /> :
        <p className="section__note">No question encoding was retained.</p>}
      <EncodedInput label="Passage prefix" encoding={passage} full={text} />
    </div>
    {!!coordinates.length && <div className="kb-stack">
      <div className="kb-coordinate-map" aria-label="All saved vector coordinates">
        {coordinates.map((item, i) => <button type="button" key={i} className="kb-coordinate selectable-card" aria-pressed={index === i} data-no-explain="selection"
          aria-label={`Inspect coordinate ${i + 1}`} onClick={() => setIndex(i)}>
          <svg viewBox="0 0 20 34" aria-hidden="true">
            <path d="M 0 17 H 20" className="kb-bar-axis" />
            {[{ value: item.value, x: 3, className: "kb-coordinate-question" }, { value: item.other, x: 11, className: "kb-coordinate-passage" }].map(bar => {
              if (bar.value == null) return null;
              const h = 15 * bar.value / (max || 1);
              return <rect key={bar.x} x={bar.x} y={17 - Math.max(0, h)} width="6" height={Math.abs(h)} className={bar.className} />;
            })}
          </svg>
          <span>{i + 1}</span>
        </button>)}
      </div>
      <p className="section__note">Each pair shows a question value on the left and a passage value on the right. The same scale applies to every coordinate. Bars below the line are negative.</p>
      <Explained id="knowledge.search.vector_coordinate">
        {control => <label>Vector coordinate <select {...control} value={String(index)} onChange={event => setIndex(Number(event.target.value))}>
          {coordinates.map((_, i) => <option key={i} value={i}>{i + 1}</option>)}
        </select></label>}
      </Explained>
      {coordinates[index] && <figure className="kb-stack">
        <figcaption>Coordinate {index + 1} · shared scale from −{max} to {max}</figcaption>
        <div className="kb-vector-line"><span>Question {number(coordinates[index].value)}</span><SignedBar value={coordinates[index].value ?? 0} scale={max} /></div>
        <div className="kb-vector-line"><span>Passage {number(coordinates[index].other)}</span><SignedBar value={coordinates[index].other ?? 0} scale={max} /></div>
      </figure>}
      <Table label="Saved vector coordinates" headings={["Coordinate", "Question", "Passage", "Product"]}>
        {coordinates.map((item, i) => <tr key={i} data-selected={i === index}>
          <th scope="row"><button type="button" className="button button--small" aria-pressed={index === i} data-no-explain="selection"
            onClick={() => setIndex(i)}>{i + 1}</button></th>
          <td>{number(item.value)}</td><td>{number(item.other)}</td><td>{number(item.product)}</td></tr>)}
      </Table>
      {coordinates[index] && <p className="num">Coordinate {index + 1} contributes {number(coordinates[index].product)} to the dot product.</p>}
      <p className="num">Dot product {number(dense.dot_product)} ÷ (question norm {dense.query_norm} × passage norm {dense.chunk_norm}) = cosine {number(candidate.score)}</p>
    </div>}
  </div>;
}

const four = (value: number) => value.toLocaleString("en-GB", { maximumFractionDigits: 4 });

function RankReading({ search, candidate }: { search: SearchReceipt; candidate: Candidate }) {
  const matches = candidate.bm25?.term_counts.flatMap(([index]) => search.query_terms[index]?.term ?? []);
  if (matches?.length && candidate.bm25) {
    const parts = candidate.bm25.term_counts.map(([index], row) =>
      `“${search.query_terms[index]?.term ?? ""}” ${four(candidate.bm25?.term_scores[row] ?? 0)}`);
    return <>
      <p className="section__note">The search matched {matches.map(term => `“${term}”`).join(", ")} in this passage.</p>
      {candidate.score !== null && <p className="num">
        Score = {parts.join(" + ")} = {four(candidate.score)}, one part per matched word, each rounded to 4 decimal places.
        A word found in fewer passages adds more, other things being equal. Technical shows each step.</p>}
    </>;
  }
  const encoding = candidate.dense?.encoding;
  if (encoding) return <div className="kb-stack">
    <p className="section__note">The search model read {encoding.original_count - encoding.omitted_count} of {encoding.original_count} passage characters.
      {encoding.unknown_positions.length > 0 && ` ${encoding.unknown_positions.length} ${encoding.unknown_positions.length === 1 ? "character became an unknown token" : "characters became unknown tokens"}.`}</p>
    {encoding.omitted_count > 0 && <Text label="Exact passage prefix used by the search model">{encoding.encoded_prefix}</Text>}
  </div>;
  const minilm = candidate.minilm?.encoding;
  return minilm ? <p className="section__note">MiniLM recorded {minilm.content_count} text tokens in {minilm.stretches.length} input groups for this passage.
    {minilm.omitted_utf16_units > 0 && ` It left out ${minilm.omitted_utf16_units} UTF-16 text units before encoding.`}</p> : null;
}

const timingSteps: [keyof SearchTimings, string][] = [
  ["source_load_ms", "Open verified snapshot"], ["asset_verification_ms", "Verify MiniLM files"],
  ["encoder_input_ms", "Prepare MiniLM input"], ["model_load_ms", "Load encoder"],
  ["encoding_question_ms", "Encode question"], ["encoding_passages_ms", "Encode passages"],
  ["scoring_ms", "Score and rank"], ["projection_ms", "Fit passage map"],
];

function Measurements({ search }: { search: SearchReceipt }) {
  return <details className="kb-details">
    <summary>Question-time measurements</summary>
    <p className="section__note">Document preparation creates the saved snapshot before this search. Search reads the snapshot and ranks passages. These timings cover search phases, excluding answer generation. Separate process startup and receipt saving are outside the phase rows.</p>
    <Table label="Search execution timings" headings={["Operation", "Measured wall time"]}>
      {timingSteps.map(([key, label]) => {
        const ms = search.timings?.[key];
        return <tr key={key}><th scope="row">{label}</th><td>{ms == null ? "Unavailable" : `${ms.toLocaleString("en-GB", { maximumFractionDigits: 3 })} ms`}</td></tr>;
      })}
    </Table>
  </details>;
}

export function RetrievalEvidence({ search, snapshot, level, chosen, onChoose, inspected, passageHeading, onInspect, disabled }: Props) {
  const [page, setPage] = useState(0);
  const [all, setAll] = useState(false);
  const heading = useId();
  const include = useExplained("knowledge.search.include");
  const ranked = useMemo(() => search.candidates.filter(item => item.rank !== null), [search.candidates]);
  const chunks = useMemo(() => new Map(snapshot?.chunks.map(item => [item.id, item])), [snapshot]);
  const candidate = search.candidates.find(item => item.chunk_id === inspected) ?? ranked[0];
  const chunk = candidate && chunks.get(candidate.chunk_id);
  const records = useMemo(() => new Map(snapshot?.records.map(item => [item.id, item])), [snapshot]);
  const record = chunk && records.get(chunk.record_id);
  const current = level === "Beginner" ? ranked : all ? search.candidates : ranked;
  const activePage = Math.min(page, Math.max(0, Math.ceil(current.length / pageSize) - 1));
  const ties = new Map<number, number>();
  for (const row of ranked) if (row.score !== null) ties.set(row.score, (ties.get(row.score) ?? 0) + 1);
  const scale = search.retrieval.kind === "bm25" ? Math.max(0, ...ranked.map(item => item.score ?? 0)) : 1;
  return <section className="kb-panel" aria-labelledby={heading}>
    <div className="kb-head"><h2 id={heading}>Search only</h2><span><RetrievalTitle kind={search.retrieval.kind} /></span></div>
    <p className="kb-wrap"><strong>Question</strong> {search.question}</p>
    <p>{search.candidate_count} candidates · {ranked.length} ranked · {chosen.length} selected · {search.elapsed_ms.toLocaleString("en-GB", {maximumFractionDigits: 3})} ms to search</p>
    <p className="section__note">Read a ranked passage, then tick the passages you want to put into the answer model’s input. A score orders passages for this question.
      {level === "Beginner" && " Scores are rounded to 4 decimal places here; Technical shows them in full."}</p>
    {search.no_match_reason && <Empty title="No ranked passages" hint={`${noMatches[search.no_match_reason]} You can still ask a model without passages.`} />}
    {candidate && level !== "Beginner" && <Explained id="knowledge.search.show_unranked">
      {control => <label className="kb-check">
        <input {...control} type="checkbox" checked={all} onChange={event => { setAll(event.target.checked); setPage(0); }} /> Show unranked candidates
      </label>}
    </Explained>}
    {!!current.length && onChoose && <ControlHelp {...include.help} />}
    {!!current.length && onChoose && <span hidden id={`${heading}-include`}>Include in model input</span>}
    {!!current.length && <Table label="Ranked passage scores" headings={["Rank", "Passage", "Score", onChoose ? "Include" : "Selection"]}>
      {current.slice(activePage * pageSize, (activePage + 1) * pageSize).map(item => {
        const itemChunk = chunks.get(item.chunk_id);
        const itemRecord = itemChunk && records.get(itemChunk.record_id);
        const selected = chosen.includes(item.chunk_id);
        return <tr key={item.chunk_id} data-selected={item.chunk_id === candidate?.chunk_id}>
          <th scope="row" id={`${heading}-${item.chunk_id}`}>{item.rank ?? "Unranked"}</th>
          <td><button type="button" className="button button--small" aria-pressed={item.chunk_id === candidate?.chunk_id} data-no-explain="selection"
            onClick={() => onInspect(item.chunk_id)}>Inspect {item.rank !== null ? `rank ${item.rank}` : short(item.chunk_id)}</button>
            <small>{itemRecord && recordName(itemRecord)}</small>
            <small>{itemChunk && `${splitTitle[itemChunk.split]} · characters ${itemChunk.start}–${itemChunk.end}`}</small></td>
          <td>{item.score !== null && <SignedBar value={item.score} scale={scale} />}{level === "Beginner" && item.score !== null ? four(item.score) : number(item.score)}
            {item.score !== null && (ties.get(item.score) ?? 0) > 1 && <small>Exact tie · passage ID order</small>}
            {item.reason && <small>{reasonLabel[item.reason]}</small>}</td>
          <td>{onChoose && item.rank !== null ? <input type="checkbox" checked={selected} disabled={disabled || !selected && chosen.length >= 10}
            data-explain="knowledge.search.include" aria-labelledby={`${heading}-include ${heading}-${item.chunk_id}`}
            aria-describedby={include.help.describedId} onChange={event =>
              onChoose(event.target.checked ? [...chosen, item.chunk_id] : chosen.filter(id => id !== item.chunk_id))} /> :
            selected ? "Selected" : "—"}</td>
        </tr>;
      })}
    </Table>}
    {current.length > pageSize && <div className="kb-actions">
      <button className="button button--small" type="button" data-no-explain="paging" disabled={activePage === 0} onClick={() => setPage(activePage - 1)}>Previous ranks</button>
      <span>{activePage * pageSize + 1}–{Math.min(current.length, (activePage + 1) * pageSize)} of {current.length}</span>
      <button className="button button--small" type="button" data-no-explain="paging" disabled={(activePage + 1) * pageSize >= current.length} onClick={() => setPage(activePage + 1)}>Next ranks</button>
    </div>}
    {chunk && (candidate?.rank !== null || all || inspected === candidate?.chunk_id) && <div className="kb-stack">
      <h3 ref={passageHeading} tabIndex={-1}>{candidate?.rank === null ? "Unranked passage" : `Passage at rank ${candidate?.rank}`}</h3>
      {candidate && <RankReading search={search} candidate={candidate} />}
      <p className="section__note">Stable passage ID <code>{chunk.id}</code> · {chosen.includes(chunk.id) ? "Selected for model input review" : "Outside the current passage selection"}</p>
      {record ? <><p>{recordName(record)} · {splitTitle[chunk.split]}</p><PassageSpan record={record} chunk={chunk} overlap={0} /></> : <Text>{chunk.text}</Text>}
    </div>}
    <VisualReading
      what="Saved passages ranked for the question above. Retrieval finds text to read; a separate answer model can then use the selected passages in its input."
      how={search.retrieval.kind === "bm25"
        ? "The word-match score adds contributions from matching words, adjusted for their rarity and passage length. Bars share a scale relative to the largest score in this result."
        : "The encoder turns the question and each passage into lists of numbers. Cosine compares their direction, from −1 to 1. The score orders passages; it is not an answer probability."}
      why="Check why the passage ranked here before handing its text to the answer model."
      notice={candidate ? <>Inspected passage <code>{short(candidate.chunk_id)}</code>: rank {candidate.rank ?? "unavailable"}, score {number(candidate.score)}. {chosen.includes(candidate.chunk_id) ? "It is selected for the answer input." : "It is not selected for the answer input."}</> : "There are no usable ranked passages in this saved result."}
      source={<>Search <code>{search.id}</code> against snapshot <code>{short(search.snapshot_id)}</code>, with {search.candidate_count} candidate passages. The shown question and saved scoring settings belong to that search.</>}
      limits="Different retrieval methods use different score scales. Higher rank does not establish truth or support; read the source. Editing a note does not change this saved snapshot or previously saved answer."
    />
    <Measurements search={search} />
    {search.retrieval.kind !== "bm25" && <Projection projection={search.projection} space={search.projection_space} candidates={search.candidates}
      inspected={candidate?.chunk_id} chosen={chosen} level={level} onInspect={id => {
        const position = current.findIndex(item => item.chunk_id === id);
        if (position >= 0) setPage(Math.floor(position / pageSize));
        onInspect(id);
      }} />}
    {level !== "Beginner" && candidate && (candidate.rank !== null || all || inspected === candidate.chunk_id) &&
      (search.retrieval.kind === "bm25" ? <BM25 search={search} candidate={candidate} /> :
        search.retrieval.kind === "base_minilm" && search.minilm_query
          ? <MiniLMEvidenceView key={candidate.chunk_id} query={search.minilm_query} candidate={candidate} />
          : <Dense key={candidate.chunk_id} search={search} candidate={candidate} text={chunk?.text} />)}
    {level !== "Beginner" && !ranked.length && search.encoded_query && <EncodedInput label="Question prefix" encoding={search.encoded_query} full={search.question} />}
    {level === "Developer" && <Developer label="Saved retrieval identity and selected candidate" source={search.retrieval.kind === "base_minilm" ? "server/modellab/knowledge/minilm_worker.py" : "server/modellab/knowledge/retrieval.py"}
      value={{ id: search.id, digest: search.digest, snapshot_digest: search.snapshot_digest, retrieval: search.retrieval, selected_chunk_ids: chosen, minilm_query: search.minilm_query, candidate }} />}
  </section>;
}
