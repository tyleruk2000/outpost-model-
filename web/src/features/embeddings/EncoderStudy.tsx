import { VisualReading } from "../../components/VisualReading";
import { formatCount, utf8Length } from "../../components/format";
import { useLimits, type TextLimit } from "../../api/limits";
import { fitsTextLimit } from "../../components/TextLimitNote";
import { Explained } from "../../components/ControlHelp";
import { type FormEvent, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import type { RunInfo } from "../../api/types";
import { Heatmap } from "../../components/Heatmap";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LearningFlow } from "../../components/LearningFlow";
import { Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip, visibleText } from "../../components/TokenStrip";
import { prepareEvidencePath } from "./evidenceLinks";
import { ObservationDetails, RequestFeedback } from "./EncoderMeasurements";
import { EncoderReplay } from "./EncoderReplay";
import { EncoderInputPicker } from "./ScratchControls";
import { numberReading, scratchApi, verifyStep, type EncodedInput, type EncoderInput, type InspectReceipt } from "./scratchApi";
import type { RankInspection } from "./scratchLinks";
import { settledEncoder, useSavedEvidence } from "./scratchState";
import { partNumber } from "../../components/partNumbers";

/** Whether an input can be read: text within the server's byte limit (`GET /api/limits`), or a chosen record. */
const fits = (value: EncoderInput, limit: TextLimit | undefined) =>
  value.kind === "text" ? !limit || fitsTextLimit(value.text, limit) : !!value.id;
const coordinateNames = Array.from({ length: 32 }, (_, index) => String(index));

export function EncoderStudy({ run, bundle, step, confirmed, permission, rankInspection }: {
  run: RunInfo; bundle: string; step: number; confirmed: boolean; permission: string; rankInspection: RankInspection | undefined;
}) {
  const [primary, setPrimary] = useState<EncoderInput>({ kind: "query", id: rankInspection?.question ?? "" });
  const [against, setAgainst] = useState<EncoderInput | null>(rankInspection ? { kind: "passage", id: rankInspection.passage } : null);
  const [head, setHead] = useState(0);
  const [coordinate, setCoordinate] = useState(0);
  const [pad, setPad] = useState(false);
  const evidence = useSavedEvidence<InspectReceipt>(run, [step], permission);
  const textLimit = useLimits().data?.text.encoder_text;
  const result = evidence.state.status === "ready" ? evidence.state.value : null;
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const canRead = !evidence.busy && evidence.state.status !== "pending" && fits(primary, textLimit) && (!against || fits(against, textLimit));

  useLayoutEffect(() => {
    if (result) resultHeading.current?.focus();
  }, [result]);

  function read(index = coordinate) {
    if (!canRead) return;
    void evidence.submit(async signal => {
      const reply = await scratchApi.inspect(run.id, {
        step, input: primary, ...(against ? { against } : {}), head, coordinate: index,
        ...(pad ? { pad_to: 64 } : {}), ...(confirmed ? { confirm_private: true as const } : {}),
      }, signal);
      verifyStep(reply, run, bundle, step);
      if (rankInspection && reply.revision !== rankInspection.revision) {
        throw new Error("The saved weights changed since this rank comparison. Compare the ranks again to inspect the new score.");
      }
      if (!matchesInput(reply.input, primary) || (against ? !reply.against || !matchesInput(reply.against, against) : reply.against !== null) ||
        reply.input.coordinate.index !== index || !reply.input.trace.head_indices.includes(head) ||
        (pad ? reply.padding?.width !== 64 : reply.padding !== null)) {
        throw new Error("The reply did not match the input and controls you chose. Inspect again.");
      }
      return reply;
    });
  }

  function submit(event: FormEvent) { event.preventDefault(); read(); }
  return <div className="corpus-stack">
    <p><strong>Why open saved weights?</strong> You can follow the measured numbers from the text to the vector without changing the weights.</p>
    <form className="corpus-stack" onSubmit={submit}>
      {rankInspection && primary.kind === "query" && primary.id === rankInspection.question &&
        against?.kind === "passage" && against.id === rankInspection.passage &&
        <p>The question and passage from Evaluate are selected. Inspect the saved weights to see which numbers produced their score.</p>}
      <div className="scratch-inputs">
        <EncoderInputPicker bundle={bundle} input={primary} allowFinal={settledEncoder(run)}
          change={input => { if (input) setPrimary(input); evidence.clear(); }} />
        <EncoderInputPicker bundle={bundle} input={against} allowFinal={settledEncoder(run)} optional
          change={input => { setAgainst(input); evidence.clear(); }} />
      </div>
      <div className="corpus-fields">
        <Explained id="embeddings.inspect.head">{control => <label>Attention head
          <select {...control} value={head} onChange={event => { setHead(Number(event.target.value)); evidence.clear(); }}>
            <option value={0}>Head {partNumber(0)}</option><option value={1}>Head {partNumber(1)}</option>
          </select>
        </label>}</Explained>
        <Explained id="embeddings.inspect.coordinate">{control => <label>Vector coordinate
          <select {...control} value={coordinate} onChange={event => { setCoordinate(Number(event.target.value)); evidence.clear(); }}>
            {coordinateNames.map(index => <option key={index} value={index}>{index}</option>)}
          </select>
        </label>}</Explained>
      </div>
      <Explained id="embeddings.inspect.padding" live={result?.padding ? <p>Largest difference {result.padding.max_abs_difference} against a tolerance of {result.padding.tolerance}.</p> : undefined}>{control => <label className="corpus-check"><input {...control} type="checkbox" checked={pad} onChange={event => { setPad(event.target.checked); evidence.clear(); }} />
        Compare with padding up to 64 pieces</label>}</Explained>
      {textLimit && ([primary, against] as const).some(item => item?.kind === "text" && !fits(item, textLimit)) &&
        <p role="status">Each text field accepts at most {formatCount(textLimit.bytes)} UTF-8 bytes{([primary, against] as const)
          .filter(item => item?.kind === "text").map(item => item?.kind === "text" ? ` (${formatCount(utf8Length(item.text))} now)` : "").join("")}. A letter outside plain English takes 2 to 4 bytes.</p>}
      <Explained action="embeddings.inspect.run">{control => <button {...control} type="submit" className="button button--primary" disabled={!canRead}>Inspect saved weights</button>}</Explained>
    </form>
    {evidence.busy && <p role="status">Wait for the storage or run action to finish before inspecting.</p>}
    {evidence.state.status === "pending" && <Loading label="Measuring the exact saved encoder" />}
    <RequestFeedback status={evidence.state.status} error={evidence.state.status === "error" ? evidence.state.error : undefined} retry={() => read()} />
    {result && <section className="corpus-stack scratch-result" aria-label="Measured encoder calculation">
      <h3 tabIndex={-1} ref={resultHeading}>Measured calculation from update {step}</h3>
      <MeasuredEncoder key={JSON.stringify([result.input.kind, result.input.id, result.input.text, head])}
        result={result} chooseCoordinate={index => { setCoordinate(index); read(index); }} />
      <ObservationDetails observation={result.observation} step={step} />
      <details><summary>Exact saved weights and trace dimensions</summary>
        <dl className="corpus-data"><dt>Checkpoint revision</dt><dd><code>{result.revision}</code></dd>
          <dt>Character table SHA-256</dt><dd><code>{result.tokeniser_sha256}</code></dd>
          <dt>Hidden row dimensions</dt><dd>{result.input.trace.shapes.hidden?.join(" × ")}</dd>
          <dt>Attention dimensions</dt><dd>{result.input.trace.shapes.attention?.join(" × ")}</dd></dl>
      </details>
    </section>}
    {/* The drawing follows the evidence: the chosen input and, once read, its measured calculation. */}
    <LearningFlow label="How the encoder reads one text" steps={[
      { visual: "pieces", label: "Read pieces", detail: <>Each retained piece gets a <GlossaryTerm term="hidden row" />: a list of 32 numbers the encoder works on for that position.</>, why: "The numbers let the same encoder read questions and passages." },
      { visual: "layers", label: "Mix positions", detail: <>One layer with two <GlossaryTerm term="attention heads" />: two separate calculations of how much each position draws on the others.</>, why: "A piece can draw on surrounding text, including later pieces." },
      { visual: "compare", label: "Combine rows", detail: <>Average the rows that hold text. <GlossaryTerm term="padding">Padding</GlossaryTerm>, the empty slots that make inputs the same length, is left out by a <GlossaryTerm term="content mask">mask</GlossaryTerm> that marks which slots hold text.</>, why: "Different lengths become lists of the same size." },
      { visual: "scores", label: "Set the length to one", detail: <>A vector of 32 <GlossaryTerm term="coordinate">coordinates</GlossaryTerm> (one number each), <GlossaryTerm term="L2 normalisation">scaled to length 1</GlossaryTerm>.</>, why: "The score can compare direction." },
    ]} />
    <EncoderReplay run={run} bundle={bundle} step={step} confirmed={confirmed} permission={permission} inspectedRevision={result?.revision} />
  </div>;
}

function matchesInput(observed: EncodedInput, requested: EncoderInput) {
  return observed.kind === requested.kind && (requested.kind === "text" ? observed.text === requested.text : observed.id === requested.id);
}

function EncoderSource({ input, bundle }: { input: EncodedInput; bundle: string }) {
  if (!input.id || !input.source_url) return null;
  return <Link to={prepareEvidencePath(bundle, input.kind === "query" ? { question: input.id } : { passage: input.id })}>
    {input.kind === "query" ? "Open the saved question and grades" : "Open the source passage"}
  </Link>;
}

function MeasuredEncoder({ result, chooseCoordinate }: { result: InspectReceipt; chooseCoordinate: (index: number) => void }) {
  const input = result.input;
  const [position, setPosition] = useState(0);
  const selectedRow = input.trace.query_positions.indexOf(position);
  const attention = input.trace.attention[0]?.[0]?.[selectedRow] ?? [];
  const hidden = input.trace.hidden[0]?.[position];
  const tokens = input.pieces.map(piece => ({ id: piece.id, text: piece.kind === "pad" ? "PAD" : piece.kind === "unknown" ? "UNK" : piece.text }));
  const vector = input.trace.vectors[0] ?? [];
  const otherVector = result.against?.trace.vectors[0];
  const coordinate = input.coordinate.index;
  const laterPosition = input.mask.findIndex((kept, index) => kept && index > position);
  const shownWeights = [position, laterPosition].filter(index => index >= 0 && attention[index] !== undefined);
  const labels = input.pieces.map((piece, index) => `${index} · ${piece.kind === "pad" ? "PAD" : piece.kind === "unknown" ? "UNK" : piece.text}`);
  return <>
    <div className="scratch-inset corpus-stack">
      <strong>Pieces read by the encoder</strong>
      <p>{input.kept_count} of {input.original_count} pieces kept · {input.omitted_count} pieces left out at the end · {input.unknown_count} unknown</p>
      <TokenStrip tokens={tokens} selected={position} onSelect={setPosition} explain="embeddings.study.piece" label="Encoder input pieces"
        marks={Object.fromEntries(input.pieces.flatMap((piece, index) => piece.kind === "unknown" ? [[index, "unknown" as const]] : []))}
        shades={input.pieces.map((piece, index) => !input.mask[index] ? { step: null, note: "PAD, outside the text and the average" }
          : piece.kind === "unknown" ? { step: null, note: "Unknown character, still included in the average" } : null)} />
      {!!input.omitted_count && <details>
        <summary>Read the {input.omitted_count} pieces left out at the end</summary>
        <pre className="corpus-stored" aria-label="Omitted suffix">{Array.from(input.text).slice(input.kept_count).join("")}</pre>
      </details>}
      <EncoderSource input={input} bundle={result.bundle_id} />
      {input.vector_status !== "valid" && <p role="status">{input.vector_status === "empty" ? "No text pieces contribute. This vector is unavailable for ranking."
        : "The combined vector is too close to zero to rank."}</p>}
    </div>
    <div className="scratch-inputs">
      <section className="scratch-inset corpus-stack" aria-label="Measured attention">
        <h3>Attention for piece {position}</h3>
        <VisualReading
          what="How this encoder position mixes information from other text positions in the selected attention head. These are temporary results for this input, not the saved model weights."
          how="Each square is a source position. Its colour and number show its share of attention from 0 to 1. Padding is excluded. This encoder can read later positions as well as earlier ones."
          why="Mixing positions lets a character’s representation depend on the surrounding text before the encoder combines the rows into a single passage or question vector."
          notice={input.mask[position] && attention[position] !== undefined
            ? `At position ${position}, this head assigns ${numberReading(attention[position]!)} to that same position. The remaining eligible positions contribute according to their own shown weights.`
            : "Choose a real text position; padding supplies no readable attention row here."}
          source={<>Run <code>{result.run_id}</code>, saved step {result.step}, selected head {input.trace.head_indices[0] ?? 0}. The retained trace uses the displayed input pieces and mask.</>}
          limits="Attention is one mixing operation, not a full explanation of the final similarity or an indication of human-like understanding. Inspect the hidden rows, average and final vector to follow the rest."
        />
        <p>These weights show how much this head draws from each visible position. Later positions can contribute too.
          {input.mask[position] && attention.length > 0 && ` The ${input.kept_count} weights add up to 1, so an even spread would give each about ${numberReading(1 / input.kept_count)}.`}</p>
        {input.mask[position] && attention.length ? <>
          <Heatmap label="Measured weights from the selected piece" values={[attention]} domain={[0, 1]} curve="sqrt" rowHeight={22} maxCell={25}
            colLabels={labels} drawLabels={false} isNone={(_row, index) => !input.mask[index]} noneLabel="Padding" strongest={0}
            formatValue={numberReading} legendCaption="weight from 0 to 1" />
          <dl className="scratch-facts" aria-label="Two measured attention weights">
            {shownWeights.map(index => <div key={index}>
              <dt>{index === position ? "This piece" : "A later piece"} · {index} <code>{visibleText(tokens[index]?.text ?? "")}</code></dt>
              <dd>{numberReading(attention[index]!)}</dd>
            </div>)}
          </dl>
          <details><summary>Read the weights as numbers</summary>
            <TableScroll label="Measured attention weights">
              <table className="data-table"><thead><tr><th scope="col">Reads from</th><th scope="col">Weight</th></tr></thead>
                <tbody>{attention.map((value, index) => <tr key={index}>
                  <th scope="row">{labels[index]}</th><td>{input.mask[index] ? numberReading(value) : "Padding"}</td>
                </tr>)}</tbody>
              </table>
            </TableScroll>
          </details>
        </> : <p>Choose a piece from the text to read its attention weights.</p>}
        {hidden?.[coordinate] !== undefined && input.mask[position] && <p>Hidden row {position}, coordinate {coordinate} = {numberReading(hidden[coordinate])}.</p>}
      </section>
      <section className="scratch-inset corpus-stack" aria-label="Masked mean calculation">
        <h3>From hidden rows to a unit vector</h3>
        <p>Follow coordinate {coordinate} from the text rows into the final vector.</p>
        <CoordinateReading input={input} position={position} showRows />
        {result.padding && <p role="status">
          Padding check · {result.padding.unpadded_count} rows before and {result.padding.padded_count} rows after.
          Largest measured change {numberReading(result.padding.max_abs_difference)}.
          Tolerance {numberReading(result.padding.tolerance)} · {result.padding.within_tolerance ? "within tolerance" : "outside tolerance"}.
        </p>}
      </section>
    </div>
    <section className="corpus-stack" aria-label="Full 32-coordinate vectors">
      <h3>Read all 32 coordinates</h3>
      <VisualReading
        what="One fixed-length numerical representation of the whole question or passage. The encoder averages the eligible hidden rows and scales that list to unit length."
        how="Rows are texts and columns are numerical coordinates. Blue means negative and red positive relative to the displayed range. Neither colour means good or bad; a coordinate has no assigned word or topic meaning."
        why="Fixed-length vectors let questions and passages be compared even when their text lengths differ. Cosine uses the direction across all coordinates, not a single square."
        notice={`Selected coordinate ${coordinate}: ${vector[coordinate] === undefined ? "unavailable" : numberReading(vector[coordinate]!)} in the primary vector.${otherVector ? ` Comparison: ${otherVector[coordinate] === undefined ? "unavailable" : numberReading(otherVector[coordinate]!)}.` : ""}`}
        source={<>Measured from saved step {result.step} of run <code>{result.run_id}</code>, using the text rows and mask above. The table and coloured squares show the same returned values.</>}
        limits="One matching coordinate or similar colour does not establish semantic similarity. Use the full-vector score and judge retrieval against actual relevant passages."
      />
      <p>Choose a square to measure that coordinate from the same saved weights.</p>
      <div className="scratch-vector-rows">
        <div aria-hidden="true"><span>{input.kind === "query" ? "Question" : input.kind === "passage" ? "Passage" : "Text"}</span>
          {result.against && <span>{result.against.kind === "query" ? "Question" : result.against.kind === "passage" ? "Passage" : "Comparison"}</span>}
        </div>
        <Heatmap label="32 vector coordinates" values={otherVector ? [vector, otherVector] : [vector]}
          rowLabels={otherVector ? ["Primary", "Comparison"] : ["Primary"]} colLabels={coordinateNames}
          selected={{ col: coordinate }} onSelect={cell => chooseCoordinate(cell.col)} scale="diverging"
          rowHeight={25} maxCell={30} strongest={0} drawLabels={false} />
      </div>
      {result.against && <div className="scratch-inset corpus-stack">
        <EncoderSource input={result.against} bundle={result.bundle_id} />
        <p>At coordinate {coordinate}, multiply the two unit-vector values to find this coordinate’s contribution.</p>
        <dl className="scratch-facts">
          <div><dt>Coordinate product</dt><dd>{result.similarity?.contribution == null ? "Unavailable" : numberReading(result.similarity.contribution)}</dd></div>
          <div><dt>Full cosine · all 32 coordinates</dt><dd>{result.similarity?.cosine == null ? "Unavailable" : numberReading(result.similarity.cosine)}</dd></div>
        </dl>
        <details><summary>Comparison coordinate details</summary><CoordinateReading input={result.against} /></details>
      </div>}
      <details><summary>Read the vector coordinates as numbers</summary>
        <TableScroll label="Full vector values">
          <table className="data-table"><thead><tr><th scope="col">Coordinate</th><th scope="col">Primary</th>{otherVector && <th scope="col">Comparison</th>}</tr></thead>
            <tbody>{vector.map((value, index) => <tr key={index}><th scope="row">{index}</th><td>{numberReading(value)}</td>
              {otherVector && <td>{otherVector[index] === undefined ? "Unavailable" : numberReading(otherVector[index])}</td>}</tr>)}</tbody>
          </table>
        </TableScroll>
      </details>
      <details><summary>Read a slice of the hidden rows</summary>
        {!!input.trace.hidden[0]?.length && <Heatmap label="Hidden rows for this text" values={input.trace.hidden[0]} rowLabels={labels}
          colLabels={coordinateNames} scale="diverging" selected={{ row: position, col: coordinate }} maxCell={12}
          isNone={row => !input.mask[row]} noneLabel="Padding" strongest={0} drawLabels={false} />}
        <Link to="/guides/embedding-training#3-combine-the-rows-into-one-passage-vector">Read the masked mean calculation</Link>
      </details>
    </section>
  </>;
}

function CoordinateReading({ input, position = 0, showRows = false }: { input: EncodedInput; position?: number; showRows?: boolean }) {
  const { index, sum, count, mean, norm, value } = input.coordinate;
  const hidden = input.trace.hidden[0] ?? [];
  const contributors = input.mask.flatMap((kept, slot) => kept && hidden[slot]?.[index] !== undefined ? [slot] : []);
  const visible = contributors.slice(0, 3);
  if (contributors.includes(position) && !visible.includes(position)) visible.push(position);
  const padding = input.pieces.length - count;
  return <>
    {showRows && !!visible.length && <div>
      <strong>Contributing hidden rows · visible slice</strong>
      <ul className="corpus-list scratch-row-values" aria-label="Contributing hidden row values">
        {visible.map(slot => <li key={slot}>
          <span>Piece {slot} <code>{input.pieces[slot]?.kind === "unknown" ? "UNK" : visibleText(input.pieces[slot]?.text ?? "")}</code></span>
          <strong>{numberReading(hidden[slot]![index]!)}</strong>
        </li>)}
      </ul>
      <p className="corpus-muted">{count - visible.length > 0 ? `${count - visible.length} more contributing rows. ` : ""}
        {padding > 0 ? `${padding} PAD ${padding === 1 ? "row is" : "rows are"} excluded from the sum and count.` : "Each row shown contains text."}</p>
    </div>}
    {count === 0 ? <p>No text rows contribute to a mean or a unit vector.</p> :
      <ol className="corpus-strip scratch-coordinate" aria-label="Measured coordinate steps">
        <li><span>Sum of text rows</span><strong>{numberReading(sum)}</strong></li>
        <li className="scratch-operator"><span>Divide by rows</span><strong>÷ {count}</strong></li>
        <li><span>Mean</span><strong>{numberReading(mean)}</strong></li>
        {input.vector_status === "valid" && <li className="scratch-operator"><span>Divide by vector length</span><strong>÷ {numberReading(norm)}</strong></li>}
        <li><span>Unit coordinate</span><strong>{input.vector_status === "valid" ? numberReading(value) : "Unavailable"}</strong></li>
      </ol>}
    {showRows && !!visible.length && <Link to="/guides/embedding-training#3-combine-the-rows-into-one-passage-vector">Read how the hidden rows become a unit vector</Link>}
  </>;
}
