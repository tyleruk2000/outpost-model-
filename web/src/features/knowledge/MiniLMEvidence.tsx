import { type ChangeEvent, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { number, Table } from "./Teaching";
import type { Candidate, MiniLMEncoding } from "./types";

const pageSize = 16;

function PageNav({ label, page, count, onPage }: { label: string; page: number; count: number; onPage: (page: number) => void }) {
  if (count <= pageSize) return null;
  return <div className="kb-actions">
    <button type="button" className="button button--small" data-no-explain="paging" disabled={page === 0} onClick={() => onPage(page - 1)}>Previous {label}</button>
    <span>{page * pageSize + 1}–{Math.min(count, (page + 1) * pageSize)} of {count}</span>
    <button type="button" className="button button--small" data-no-explain="paging" disabled={(page + 1) * pageSize >= count} onClick={() => onPage(page + 1)}>Next {label}</button>
  </div>;
}

function WordPieces({ label, encoding, coordinate }: { label: string; encoding: MiniLMEncoding; coordinate: number }) {
  const [stretch, setStretch] = useState(0);
  const [page, setPage] = useState(0);
  const current = encoding.stretches[stretch]!;
  const rows = current.input_ids.slice(page * pageSize, (page + 1) * pageSize);
  const real = current.content_end - current.content_start + 2;
  const chooseStretch = (event: ChangeEvent<HTMLSelectElement>) => { setStretch(Number(event.target.value)); setPage(0); };
  const stretchOptions = encoding.stretches.map((_, index) => <option key={index} value={index}>Stretch {index + 1}</option>);
  const piece = (i: number) => {
    if (i === 0) return encoding.pieces[0];
    if (i >= real) return "[PAD]";
    if (i === real - 1) return encoding.pieces.at(-1);
    return encoding.pieces[current.content_start + i];
  };
  return <details className="kb-details">
    <summary>{label} WordPiece input</summary>
    <div className="kb-stack">
      <p>{encoding.content_count} content pieces · {encoding.stretches.length} stretches · {encoding.retained_utf16_units} UTF-16 units read
        {" · "}{encoding.omitted_utf16_units} omitted
        {encoding.invalid_reason && (encoding.invalid_reason === "empty" ? " · No content pieces" : " · Vector norm too close to zero")}</p>
      {encoding.stretches.length > 1 && (label === "Question" ? <Explained id="knowledge.minilm.question_stretch">
        {control => <label>Question stretch<select {...control} value={stretch} onChange={chooseStretch}>{stretchOptions}</select></label>}
      </Explained> : <Explained id="knowledge.minilm.passage_stretch">
        {control => <label>Passage stretch<select {...control} value={stretch} onChange={chooseStretch}>{stretchOptions}</select></label>}
      </Explained>)}
      <p className="section__note">Rows are the actual padded model input. A mask of 1 includes a position in the mean. A literal [PAD] in the source can still be a real position.</p>
      <Table label={`${label} stretch pieces and mask`} headings={["Position", "Piece", "ID", "Attention mask"]}>
        {rows.map((id, index) => {
          const i = page * pageSize + index;
          return <tr key={i}><th scope="row">{i}</th><td>{piece(i)}</td><td>{id}</td><td>{current.attention_mask[i]}</td></tr>;
        })}
      </Table>
      <PageNav label="positions" page={page} count={current.input_ids.length} onPage={setPage} />
      <p>Mean at coordinate {coordinate + 1} is {number(current.mean[coordinate])}.
        {" "}Stretch mean norm is {number(current.pooled_norm)}. Final pooled norm is {number(encoding.pooled_norm)}.</p>
    </div>
  </details>;
}

export function MiniLMEvidenceView({ query, candidate }: { query: MiniLMEncoding; candidate: Candidate }) {
  const [coordinate, setCoordinate] = useState(0);
  const [page, setPage] = useState(0);
  const evidence = candidate.minilm;
  if (!evidence) return null;
  const passage = evidence.encoding;
  const coordinates = query.coordinates.slice(page * pageSize, (page + 1) * pageSize);
  const inspect = (index: number) => { setCoordinate(index); setPage(Math.floor(index / pageSize)); };
  const product = (index: number) => evidence.dot_product === null ? null : query.coordinates[index]! * passage.coordinates[index]!;
  return <div className="kb-stack">
    <p>MiniLM reads WordPiece tokens. It averages the final hidden rows under the mask, then divides by the norm. With several stretches it combines their unit vectors using the number of content pieces in each stretch as the weight, then normalises again.</p>
    <div className="kb-two">
      <WordPieces label="Question" encoding={query} coordinate={coordinate} />
      <WordPieces label="Passage" encoding={passage} coordinate={coordinate} />
    </div>
    <Explained id="knowledge.minilm.coordinate">
      {control => <label>MiniLM vector coordinate <select {...control} value={coordinate} onChange={event => inspect(Number(event.target.value))}>
        {query.coordinates.map((_, index) => <option key={index} value={index}>{index + 1}</option>)}
      </select></label>}
    </Explained>
    <p className="num">Coordinate {coordinate + 1} multiplies {number(query.coordinates[coordinate])} × {number(passage.coordinates[coordinate])} = {number(product(coordinate))}.</p>
    <Table label="Saved MiniLM vector coordinates" headings={["Coordinate", "Question", "Passage", "Product"]}>
      {coordinates.map((value, index) => {
        const i = page * pageSize + index;
        return <tr key={i} data-selected={i === coordinate}>
          <th scope="row"><button type="button" className="button button--small" aria-pressed={i === coordinate} data-no-explain="selection"
            onClick={() => inspect(i)}>{i + 1}</button></th>
          <td>{value}</td><td>{passage.coordinates[i]}</td><td>{number(product(i))}</td>
        </tr>;
      })}
    </Table>
    <PageNav label="coordinates" page={page} count={query.coordinates.length} onPage={setPage} />
    <p className="num">Dot product {number(evidence.dot_product)} ÷ (question norm {evidence.query_norm} × passage norm {evidence.chunk_norm}) = cosine {number(candidate.score)}</p>
    <p className="section__note">The dot product adds all 384 products. A negative cosine means the vectors point partly in opposite directions. Exact score ties are ordered by stable passage ID.</p>
  </div>;
}
