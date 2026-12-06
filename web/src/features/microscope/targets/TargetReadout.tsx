import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Empty } from "../../../components/StateViews";
import { visibleText } from "../../../components/TokenStrip";
import { formatCount } from "../../../components/format";
import type { TargetData, TargetPiece, TargetRow } from "./targetsApi";

type NumberFrom = 0 | 1;

function readable(piece: TargetPiece): string {
  if (piece.kind === "unknown") return "Unknown";
  if (piece.kind === "partial_utf8") return `Bytes ${piece.bytes_hex ?? ""}`;
  return visibleText(piece.text);
}

function PieceBlock({ piece, variant, visible, selected }: {
  piece: TargetPiece; variant: "input" | "target"; visible?: boolean; selected: boolean;
}) {
  const full = readable(piece);
  const characters = Array.from(full);
  const preview = characters.length <= 14 ? full : `${characters.slice(0, 14).join("")}…`;
  return <span className="targets-piece" data-variant={variant} data-visible={visible} data-selected={selected} title={full}>
    <span>{preview}</span><small>ID {piece.id}</small>
  </span>;
}

function AccessMatrix({ mask, from }: { mask: TargetData["mask"]; from: NumberFrom }) {
  return <details className="targets-disclosure">
    <summary>Causal access matrix</summary>
    <p>Rows are prediction positions. Columns are input positions. A tick means the model can read that input.
      {mask.positions.length < mask.input_positions ? " This matrix shows the selected columns of the saved batch row." : ""}</p>
    <div className="targets-scroll" role="region" aria-label="Scroll the causal access matrix" tabIndex={0}>
      <table className="targets-table">
        <caption>Input access by prediction position</caption>
        <thead><tr><th scope="col">Prediction</th>
          {mask.positions.map(position => <th key={position} scope="col">{position + from}</th>)}</tr></thead>
        <tbody>{mask.cells.map((cells, index) => <tr key={mask.positions[index]}>
          <th scope="row">{mask.positions[index]! + from}</th>
          {cells.map((allowed, column) => <td key={mask.positions[column]} data-allowed={allowed}>
            <span aria-label={allowed ? "Can read" : "Masked"}>{allowed ? "✓" : "×"}</span>
          </td>)}
        </tr>)}</tbody>
      </table>
    </div>
  </details>;
}

function NumericRows({ result, from }: { result: TargetData; from: NumberFrom }) {
  const batch = result.mode === "next_batch";
  return <details className="targets-disclosure">
    <summary>Exact IDs and shapes</summary>
    <p>Each displayed X and Y array is {result.shown_shape[0]} × {result.shown_shape[1]}.
      {batch ? ` The full training arrays are ${result.saved_shape[0]} × ${result.saved_shape[1]}.` : ""}
      {" "}{from === 0 ? "Positions and offsets start at 0." : "Positions in the table start at 1. Split offsets start at 0."}</p>
    <div className="targets-scroll" role="region" aria-label="Scroll exact input and target IDs" tabIndex={0}>
      <table className="targets-table">
        <caption>Exact input and target IDs</caption>
        <thead><tr>{batch && <th scope="col">Batch row</th>}<th scope="col">Prediction</th>
          {result.mode !== "excerpt" && <th scope="col">Input split offset</th>}
          <th scope="col">Input X ID</th><th scope="col">Target Y ID</th><th scope="col">Expected piece</th></tr></thead>
        <tbody>{result.rows.flatMap((row, rowIndex) => row.inputs.map((id, column) =>
          <tr key={`${rowIndex}:${column}`}>
            {batch && <td>{row.batch_row! + from}</td>}
            <th scope="row">{row.column + column + from}</th>
            {row.stream_start !== null && <td>{row.stream_start + row.column + column}</td>}
            <td>{id}</td><td>{row.targets[column]}</td><td><code>{readable(row.pieces[column + 1]!)}</code></td>
          </tr>,
        ))}</tbody>
      </table>
    </div>
  </details>;
}

function PredictionStrip({ row, mask, position, onPosition, from }: { row: TargetRow; mask: TargetData["mask"]; position?: number; onPosition?: (position: number) => void; from: NumberFrom }) {
  const [localSelected, setLocalSelected] = useState(0);
  const selected = position ?? localSelected;
  const setSelected = onPosition ?? setLocalSelected;
  const track = useRef<HTMLDivElement>(null);
  const query = mask.positions[selected]!;
  const visible = mask.visible_counts[selected]!;
  const shownVisible = mask.cells[selected]!.filter(Boolean).length;
  const outside = visible - shownVisible;
  const expected = row.pieces[selected + 1]!;
  const limit = row.inputs.length - 1;

  useEffect(() => {
    const rail = track.current;
    const button = rail?.children[selected];
    if (!rail || !button) return;
    const bounds = rail.getBoundingClientRect();
    const piece = button.getBoundingClientRect();
    if (piece.left < bounds.left) rail.scrollLeft += piece.left - bounds.left;
    else if (piece.right > bounds.right) rail.scrollLeft += piece.right - bounds.right;
  }, [selected]);

  function keys(event: KeyboardEvent<HTMLDivElement>) {
    const offset = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
    const next = event.key === "Home" ? 0 : event.key === "End" ? limit : Math.max(0, Math.min(limit, selected + offset));
    if (!offset && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    setSelected(next);
    event.currentTarget.querySelector<HTMLButtonElement>(`[data-index="${next}"]`)?.focus({ preventScroll: true });
  }

  return <section className="targets-windows" aria-label="Inputs and shifted targets">
    <div className="targets-window-header">
      <div>
        <h3>See what comes next</h3>
        <p className="targets-muted">{mask.enabled ? "Causal mask on" : "Causal mask off · later inputs are also visible"}</p>
      </div>
      <div className="targets-controls" role="group" aria-label="Step through prediction positions">
        <button className="button button--small" type="button" data-no-explain="selection" disabled={selected === 0} onClick={() => setSelected(selected - 1)}>Previous prediction</button>
        <button className="button button--small" type="button" data-no-explain="selection" disabled={selected === limit} onClick={() => setSelected(selected + 1)}>Next prediction</button>
      </div>
    </div>
    <div className="targets-rail-layout">
      <div className="targets-rail-labels" aria-hidden="true"><small>Position</small><b>Input X</b><span>↓</span><b>Target Y</b></div>
      <div className="targets-rail" role="group" aria-label="Prediction positions" onKeyDown={keys} ref={track}>
        {row.inputs.map((id, index) => <button key={`${index}:${id}`} className="targets-position" data-no-explain="selection"
          type="button" data-index={index} tabIndex={index === selected ? 0 : -1} aria-pressed={index === selected}
          aria-label={`Prediction at position ${mask.positions[index]! + from}`} onClick={() => setSelected(index)}>
          <small>{mask.positions[index]! + from}</small>
          <PieceBlock variant="input" piece={row.pieces[index]!} visible={mask.cells[selected]![index]} selected={index === selected} />
          <span className="targets-connector" aria-hidden="true">↓</span>
          <PieceBlock variant="target" piece={row.pieces[index + 1]!} selected={index === selected} />
        </button>)}
      </div>
    </div>
    <div className="targets-expected" role="status" aria-live="polite">
      <p>Position {query + from} can read input {visible === 1 ? `position ${from}` : `positions ${from}–${visible - 1 + from}`}.</p>
      {outside > 0 && <p>{outside} readable {outside === 1 ? "input is" : "inputs are"} outside this displayed window.</p>}
      <p><strong>Expected next piece for position {query + from}</strong> <code>{readable(expected)}</code> <small>ID {expected.id}</small></p>
    </div>
    <p className="targets-muted">␣ space · ↵ line break · ⇥ tab</p>
  </section>;
}

/** What encoding the excerpt on its own can change, by tokeniser kind (see server/modellab/tokenisers). */
const edgeNote = {
  char: "A character tokeniser gives one ID per character, so the excerpt is split exactly as in the full split.",
  word: "A word cut at the excerpt’s start or end can become a different piece from the full split.",
  bpe: "Byte-pair rules can cut an excerpt differently from the full split.",
} as const;

function PreparedExcerpt({ result }: { result: TargetData }) {
  const excerpt = result.excerpt!;
  const separators = excerpt.origins.filter(origin => origin.kind === "separator");
  return <section className="targets-source" aria-label="Selected prepared text">
    <div><h3>Prepared text</h3>
      <p className="targets-muted">Split character offsets {formatCount(excerpt.start)}–{formatCount(excerpt.end)} (end excluded)
        {" "}of {formatCount(excerpt.split_chars)}. The saved tokeniser encoded this selection on its own.</p></div>
    {excerpt.text && <pre>{excerpt.text}</pre>}
    {separators.length > 0 && <p>{separators.length === 1 ? "Document separator" : "Document separators"} in the excerpt at zero-based
      {" "}character {separators.length === 1 ? "offset" : "offsets"} {separators.map(origin => origin.start).join(", ")}.</p>}
    {excerpt.encoded_tokens > 0 && <p>{formatCount(excerpt.encoded_tokens)} encoded {excerpt.encoded_tokens === 1 ? "piece" : "pieces"}.
      {" "}{edgeNote[result.tokeniser.type]}</p>}
    {excerpt.origins.some(origin => origin.kind === "document") && <details className="targets-disclosure">
      <summary>Prepared document positions</summary>
      <ul>{excerpt.origins.filter(origin => origin.kind === "document").map(origin =>
        <li key={origin.start}>Excerpt offsets {origin.start}–{origin.end} come from prepared document {origin.document_index! + 1}
          {" "}in source {origin.source_index! + 1}, starting at document offset {formatCount(origin.document_start!)}.</li>,
      )}</ul>
    </details>}
    {excerpt.original
      ? <details className="targets-disclosure"><summary>Retained original text</summary>
        <p>Verified text from the same document, starting at character offset {formatCount(excerpt.original.document_start)}.</p>
        <pre>{excerpt.original.text}</pre></details>
      : <p className="targets-muted">Original text for this selection is unavailable here.</p>}
  </section>;
}

function Evidence({ result }: { result: TargetData }) {
  if (!result.dataset) return null;
  const dataset = result.dataset;
  const split = result.split === "train" ? "Training split" : "Validation split";
  return <div className="targets-evidence">
    <div><strong>{split}</strong>
      <p>{dataset.split_text_match ? "The current split matches the run’s recorded text hash."
        : "The current split differs from the run’s recorded text hash."}</p>
      {result.mode === "excerpt" && <p>This is an example encoded from the current dataset.</p>}
      {result.mode === "stream_window" && <p>This selected window comes from {formatCount(result.stream_tokens!)} verified stored IDs.</p>}
      {result.split === "val" && <p>Validation windows are used to check predictions and produce no training update.</p>}
    </div>
    <details className="targets-disclosure">
      <summary>Source identity</summary>
      <dl>
        <dt>Current dataset ID</dt><dd><code>{dataset.id}</code></dd>
        <dt>Current dataset fingerprint</dt><dd><code>{dataset.current_fingerprint ?? "Unavailable"}</code></dd>
        <dt>Recorded dataset fingerprint</dt><dd><code>{dataset.recorded_fingerprint}</code></dd>
        <dt>Current prepared text hash</dt><dd><code>{dataset.current_text_sha256}</code></dd>
        <dt>Recorded prepared text hash</dt><dd><code>{dataset.recorded_text_sha256}</code></dd>
        {dataset.stream_ids_sha256 && <><dt>Verified ID stream hash</dt><dd><code>{dataset.stream_ids_sha256}</code></dd></>}
        <dt>Saved tokeniser hash</dt><dd><code>{result.tokeniser.sha256}</code></dd>
      </dl>
    </details>
  </div>;
}

const explanations = {
  weights_only: "This weights-only snapshot has no saved batch generator.",
  no_scheduled_update: "The run has already reached its last scheduled update.",
  invalid_batch_state: "The saved batch generator could not be restored.",
  invalid_sampling: "The saved sampling settings could not produce a batch from this split.",
} as const;

export function TargetReadout({ result, selectWindow, row: controlledRow, onRow, position, onPosition, numberFrom = 1 }: {
  result: TargetData; selectWindow: () => void; row?: number; onRow?: (row: number) => void; position?: number; onPosition?: (position: number) => void;
  /** The Microscope counts positions and batch rows from 0, like its typed fields and the server. The Follow page counts from 1. */
  numberFrom?: NumberFrom;
}) {
  const from = numberFrom;
  const [localRow, setLocalRow] = useState(0);
  const selectedRow = controlledRow ?? localRow;
  const setSelectedRow = onRow ?? setLocalRow;
  const active = result.rows[selectedRow];
  const batch = result.next_batch;
  if (batch.status === "unavailable") {
    return <Empty title="Next batch unavailable" hint={batch.reason ? explanations[batch.reason] : undefined}
      action={<button className="button" type="button" data-no-explain="view" onClick={selectWindow}>Select a stream window</button>} />;
  }

  return <div className="targets-readout">
    <Evidence result={result} />
    {result.excerpt && <PreparedExcerpt result={result} />}
    {active ? <>
      {batch.status === "reproduced" && <div className="targets-batch">
        <div>
          <h3>Batch for update {batch.update}</h3>
          <p>Reproduced from the saved batch state using {batch.sampling === "epochs" ? `pass ${batch.epoch} of epoch sampling` : "random sampling"}.
            The saved batch is {result.saved_shape[0]} × {result.saved_shape[1]}. This view shows {result.shown_shape[0]} × {result.shown_shape[1]}.</p>
        </div>
        <div className="targets-controls" role="group" aria-label="Displayed batch rows">
          {result.rows.map((row, index) => <button type="button" className="button button--small" data-no-explain="selection" key={row.batch_row}
            aria-pressed={index === selectedRow} onClick={() => setSelectedRow(index)}>Row {row.batch_row! + from}</button>)}
        </div>
        <p className="targets-muted">Selected row starts at token offset {formatCount(active.stream_start!)}.
          Displayed input positions {active.column + from}–{active.column + active.inputs.length - 1 + from}.</p>
      </div>}
      <PredictionStrip key={selectedRow} row={active} mask={result.mask} position={position} onPosition={onPosition} from={from} />
      <AccessMatrix mask={result.mask} from={from} />
      <NumericRows result={result} from={from} />
      <details className="targets-disclosure">
        <summary>{result.mode === "excerpt" ? "Read the decoded example pieces" : "Read the decoded token stream"}</summary>
        <p>This display decodes the shown IDs, including the final target.
          {result.mode !== "excerpt" && " Original document positions are unavailable for these stored IDs."}
          {" "}An unknown piece or part of a UTF-8 character can appear as �.</p>
        <pre>{active.decoded_text}</pre>
      </details>
    </> : <Empty title="No next piece in this selection" hint="Choose an earlier start or a longer excerpt to include an input and its successor." />}
  </div>;
}
