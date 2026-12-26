import { useState } from "react";
import { Link } from "react-router";
import { Heatmap } from "../../components/Heatmap";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip } from "../../components/TokenStrip";
import { VisualReading } from "../../components/VisualReading";
import { formatValue } from "../../components/chart";
import { formatCount, formatProbability, windowStart } from "../../components/format";
import { pieceName } from "../learning/TrainingExample";
import { TargetReadout } from "../microscope/targets/TargetReadout";
import { CaptureStageData } from "../microscope/debugger/CapturedReplay";
import { piecesForStrip } from "../microscope/prompt/promptPieces";
import type { TargetRow } from "../microscope/targets/targetsApi";
import { typeLabel } from "../../api/tokeniserQueries";
import { ArithmeticReadout } from "./ArithmeticReadout";
import { candidateNamer, unnamedReason, useLessonVocabulary } from "./candidates";
import { ArchitectureEvidence } from "./ArchitectureEvidence";
import { LossFromPrediction } from "./LossFromPrediction";
import { pieceDisplay, PredictionChange, PredictionInputs, PredictionReadout } from "./PredictionReadout";
import { selectLessonInput, type Lesson } from "./session";
import { partNumber } from "../../components/partNumbers";
import { shortId } from "../../components/recordNames";

function EmbeddingReadout({ lesson, row, canCapture }: { lesson: Lesson; row: TargetRow; canCapture: boolean }) {
  const [feature, setFeature] = useState(0);
  const model = lesson.observation.manifest;
  const record = lesson.capture?.record;
  const observed = lesson.prompt?.primary.embedding;
  const token = record ? record.embedding.token_values : observed?.token;
  const position = record ? record.embedding.position_values : observed?.position;
  const combined = record ? record.embedding.before_dropout : observed?.combined;
  const addPosition = lesson.stage === 7 && model.architecture.use_position;
  const skipPosition = lesson.stage === 7 && !model.architecture.use_position;
  const addition = addPosition && position && combined ? { position, combined } : undefined;
  const width = addition ? Math.min(token?.length ?? 0, addition.position.length, addition.combined.length) : token?.length ?? 0;
  if (!token || !width || (addPosition && !addition)) {
    return <p>{skipPosition ? "Position embeddings are switched off in this saved model. Only the token row is used. " : ""}
      Calculate the selected prediction{canCapture && " or capture an update"} to reveal the actual lookup values.</p>;
  }
  const piece = row.pieces[lesson.position]!;
  const positionIndex = record?.probe.position ?? lesson.prompt?.input.position;
  const series = [{ label: "Token row", values: token }];
  if (addition) series.push({ label: "Position row", values: addition.position }, { label: "Sum", values: addition.combined });
  const labels = series.map(row => row.label);
  const title = addition ? "Adding token and position vectors" : "Token row";
  const column = Math.min(feature, width - 1);
  const toFirstBlock = record && record.build.dropout > 0
    ? "Training can temporarily change this row through dropout before the first Transformer block uses it."
    : "The row goes to the first Transformer block.";
  return <div className="follow-prediction">
    <VisualReading what={<>{pieceName(piece)} at position {partNumber(lesson.position)} in this window has ID {piece.id}.
      That number selects row {piece.id} from the saved token table. {skipPosition && "Position embeddings are switched off. The token row passes through this stage unchanged."}</>}
      how={<>Each column is one place to hold a number, called a feature. Table rows and columns are numbered from zero.
        {addition && " The two stored rows are at the top and their temporary sum is below them. All three share a scale."}
        {" "}Blue means negative, red means positive and the neutral colour means zero.
        Stronger colour means a value further from zero. Choose a column to read it.</>}
      why={<>The lookup gives the model learned numbers it can combine across its layers.
        {" "}{addition || skipPosition || !model.architecture.use_position ? toFirstBlock
          : "The model adds the matching column of the position row next, so the same token can have a different combined row at another position."}</>}
      notice={<span role="status">Feature {column} in token-table row {piece.id}{addition
        ? <> plus the same feature in position-table row {positionIndex}. The right-hand side is the recorded float32 sum{record && " before dropout"}.
          {" "}<code>{token[column]} + {addition.position[column]} = {addition.combined[column]}</code>.</>
        : <> is <code>{token[column]}</code>.</>}</span>}
      source={<>{record ? `Training pass recorded before isolated update ${record.update}` : "Explicit evaluation with fixed weights"}.
        Saved step {model.step}, revision <code>{model.revision}</code>.</>}
      limits={<>Showing {width} of {model.architecture.n_embd} columns from the selected row. A feature’s sign and size do not identify a word meaning or determine a prediction on their own.</>} />
    <Heatmap label={title} values={series.map(row => row.values.slice(0, width))} rowLabels={labels}
      colLabels={Array.from({ length: width }, (_, index) => `Feature ${index}`)}
      selected={{ col: column }} onSelect={cell => setFeature(cell.col)}
      scale="diverging" onlyZeroNeutral rowHeight={30} strongest={0} drawLabels={width <= 12 && labels.every(label => label.length < 20)} />
    <details open={lesson.depth !== "beginner"}><summary>Exact vector values</summary>
      <TableScroll label={title}><table className="data-table"><caption>{title}</caption>
        <thead><tr><th scope="col">Feature</th>{labels.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
        <tbody>{Array.from({ length: width }, (_, i) => <tr key={i}><th scope="row">{i}</th>
          {series.map(({ label, values }) => <td key={label}>{String(values[i])}</td>)}
        </tr>)}</tbody>
      </table></TableScroll>
    </details>
  </div>;
}

function TokenEvidence({ row, vocabulary }: { row: TargetRow; vocabulary: boolean }) {
  const uses = new Map<number, number>();
  for (const id of row.ids) uses.set(id, (uses.get(id) ?? 0) + 1);
  const unique = [...new Map(row.pieces.map(piece => [piece.id, piece])).values()].sort((a, b) => a.id - b.id);
  const caption = vocabulary ? "Dictionary entries used here" : "Stored token sequence";
  return <>
    <TokenStrip tokens={row.pieces} {...piecesForStrip(row.pieces)} label="Saved example tokens" />
    <p>{vocabulary ? "Matching tokens point to the same dictionary ID." : "Read the blocks in order. The last token supplies the final target."}
      {" "}␣ space · ↵ line break · ⇥ tab</p>
    <TableScroll label={caption}><table className="data-table follow-piece-table"><caption>{caption}</caption>
      <thead>{vocabulary ? <tr><th scope="col">ID</th><th scope="col">Token</th><th scope="col">Uses here</th></tr> :
        <tr><th scope="col">Window position</th><th scope="col">Token</th><th scope="col">ID</th><th scope="col">Role</th></tr>}</thead>
      <tbody>{vocabulary ? unique.map(piece => <tr key={piece.id}>
        <th scope="row">{piece.id}</th><td><code>{pieceDisplay(piece)}</code></td><td>{uses.get(piece.id)}</td></tr>) :
        row.pieces.map((piece, index) => <tr key={index} data-target={index === row.inputs.length}>
          <th scope="row">{index}</th><td><code>{pieceDisplay(piece)}</code></td><td>{piece.id}</td>
          <td>{index === row.inputs.length ? "Final target" : "Input"}</td></tr>)}</tbody>
    </table></TableScroll>
  </>;
}
/** Stage 17's before-and-after chances, with every candidate named from the verified vocabulary. */
function NamedChange({ lesson, technical }: { lesson: Lesson; technical: boolean }) {
  const record = lesson.capture!.record;
  const vocabulary = useLessonVocabulary(lesson.targets.tokeniser);
  const name = candidateNamer(lesson.targets.rows[lesson.row]!.pieces, vocabulary, lesson.targets.tokeniser.type);
  return <PredictionChange before={record.prediction} after={record.evaluation.prediction} dropout={record.build.dropout}
    name={name} unnamed={unnamedReason(vocabulary)} technical={technical} />;
}

/**
 * `captureUnavailable` says why this save cannot make a captured update (a final step, a
 * weights-only file, a model over the debugger's limits); the stage then names only what can be done.
 */
export function StageEvidence({ lesson, datasetName, captureUnavailable }: { lesson: Lesson; datasetName?: string; captureUnavailable?: string | null }) {
  const canCapture = !captureUnavailable;
  const { stage, targets, observation, capture } = lesson;
  const model = observation.manifest; const row = targets.rows[lesson.row]!;
  const record = capture?.record;
  const technical = lesson.depth !== "beginner";
  const capturedStages: Record<number, number> = { 8: 2, 13: 5, 14: 6, 15: 7 };
  if (record && stage === 9) return <ArithmeticReadout key={capture.checksum} record={record} technical={technical} />;
  if (record && stage === 14 && record.optimiser.arithmetic) {
    const update = record.optimiser.arithmetic;
    return <>
      <h3>One selected weight through AdamW</h3>
      <p>Subtract both terms from the saved value. The gradient and its running averages shape the adaptive term.</p>
      <ol className="follow-arithmetic-flow" aria-label="From saved weight to updated weight">
        <li><span>Saved weight</span><strong>{formatValue(record.weights.before[0]!)}</strong></li>
        <li><span>Subtract decay term</span><strong>{formatValue(update.decayed_term)}</strong></li>
        <li><span>Subtract adaptive term</span><strong>{formatValue(update.adaptive_term)}</strong></li>
        <li><span>Stored updated weight</span><strong>{formatValue(update.actual_value)}</strong></li>
      </ol>
      <details open={technical}><summary>Exact optimiser values and moment table</summary><CaptureStageData record={record} index={6} /></details>
    </>;
  }
  if (record && stage === 12) {
    const { loss, prediction, probe } = record;
    const positionLoss = loss.per_position[probe.batch_row]?.[probe.position];
    const answer = row.pieces[lesson.position + 1];
    const title = "From one answer to the batch loss";
    return <>
      <TableScroll label={title}><table className="data-table follow-loss">
        <caption>{title}</caption>
        <thead><tr><th scope="col">Measurement</th><th scope="col">Value</th></tr></thead>
        <tbody>
          <tr><th scope="row">Chance of {answer ? pieceName(answer) : `ID ${prediction.target}`}
            <small>The next token came from the training text.</small></th>
            <td>{formatProbability(prediction.target_probability)}</td></tr>
          <tr><th scope="row">Position {partNumber(probe.position)} loss
            <small>A smaller chance for this answer gives a larger penalty.</small></th>
            <td>{positionLoss === undefined ? "Unavailable" : `${formatValue(positionLoss)} nats`}</td></tr>
          <tr><th scope="row">Batch mean
            <small>Average of {formatCount(loss.positions)} target {loss.positions === 1 ? "position" : "positions"}.</small></th>
            <td>{formatValue(loss.mean_nats)} nats per token</td></tr>
        </tbody>
      </table></TableScroll>
      <p>This batch was used for the update on the temporary copy. Held-back text is measured separately.</p>
      <PredictionInputs lesson={lesson} batchAverage />
      <details open={technical}><summary>Loss by training row and position</summary><CaptureStageData record={record} index={4} /></details>
    </>;
  }
  if (record && stage === 16) return <>
    <p>Evaluation after the update averaged <strong>{formatValue(record.evaluation.mean_nats)} nats per token</strong>.</p>
    <PredictionInputs lesson={lesson} batchAverage />
    <NamedChange lesson={lesson} technical={technical} />
  </>;
  if (record && capturedStages[stage] !== undefined) return <CaptureStageData record={record} index={capturedStages[stage]!} />;
  if (stage === 0 || stage === 1) return <>
    <h3>The saved example we can verify</h3><pre>{row.decoded_text}</pre>
    <p>This decodes the displayed stored IDs, including the final target. It is a window in prepared training text, not necessarily a complete sentence.</p>
    <dl><dt>Dataset</dt><dd>{targets.dataset ? <>{datasetName ?? "Name unavailable"} <code>{shortId(targets.dataset.id, "dataset")}</code></>
      : "Original dataset identity unavailable"}</dd>
      <dt>Source position</dt><dd>{windowStart(row.stream_start).replace(/^./, first => first.toUpperCase())}.{(row.stream_start ?? 0) > 0 && " The training split is saved as one long stream of token IDs; this counts the tokens before the window."}</dd>
      <dt>What was checked</dt><dd>The saved vocabulary and recorded encoded stream.</dd></dl>
    <p>Original source text and its exact character positions are not retained in this stream read. They are not reconstructed from the model’s weights.</p>
    {targets.dataset && <Link to={`/datasets/${targets.dataset.id}?view=data`}>Inspect the saved dataset and preparation record</Link>}
  </>;
  if (stage === 2 || stage === 3) return <>
    <p>This saved {typeLabel(model.tokeniser.type).toLowerCase()} vocabulary has {formatCount(model.architecture.vocab_size)} entries.</p>
    <TokenEvidence row={row} vocabulary={stage === 2} />
    {stage === 2 && <details><summary>Where fitting evidence is kept</summary><p>The tokeniser page shows the saved dictionary and any surviving fitting history.</p></details>}
    <Link to={`/tokenisers/${model.tokeniser.id}`}>Open the saved vocabulary</Link>
  </>;
  if (stage === 4) return <TargetReadout result={targets} selectWindow={() => {}} row={lesson.row} position={lesson.position}
    onRow={row => selectLessonInput({ row, position: 0 })}
    onPosition={position => selectLessonInput({ position })} />;
  if (stage === 5) return <ArchitectureEvidence manifest={model} inputIds={row.inputs} technical={lesson.depth !== "beginner"} />;
  if (stage === 6 || stage === 7) return <EmbeddingReadout lesson={lesson} row={row} canCapture={canCapture} />;
  if (stage === 10 || stage === 11) return <PredictionReadout lesson={lesson} logits={stage === 10} canCapture={canCapture} />;
  if (stage === 12) return <LossFromPrediction lesson={lesson} canCapture={canCapture} />;
  if (stage === 17) return <>
    <p>Generation uses the model’s saved step {model.step}. Each chosen token becomes part of the input for the next decision.</p>
    {lesson.generation ? <><ol className="follow-generation" aria-label="Generated continuation decisions">
      {lesson.generation.steps.map(decision => <li key={decision.index}><small>Decision {decision.index + 1}</small>
        <strong><code>{pieceDisplay(decision.token)}</code></strong><span>ID {decision.token.id} · {formatProbability(decision.selected_base_probability)}</span>
      </li>)}</ol>
      <details open={lesson.depth !== "beginner"}><summary>Exact generation decisions</summary>
        <TableScroll label="Generated decisions"><table className="data-table"><caption>Actual greedy decisions from the named saved model</caption>
          <thead><tr><th scope="col">Decision</th><th scope="col">Input IDs</th><th scope="col">Chosen ID</th><th scope="col">Token</th><th scope="col">Base probability (0–1)</th></tr></thead>
          <tbody>{lesson.generation.steps.map(decision => <tr key={decision.index}><th scope="row">{decision.index + 1}</th><td>{decision.ids.join(", ")}</td><td>{decision.token.id}</td>
            <td><code>{pieceDisplay(decision.token)}</code></td><td>{decision.selected_base_probability}</td></tr>)}</tbody></table></TableScroll>
      </details></>
      : <p>Choose Generate three tokens to run inference deliberately. Moving to this stage does not generate anything.</p>}
  </>;
  if (!canCapture) return <p>This operation’s actual training values need a captured update, which this save cannot make: see the note below.</p>;
  return <p>Capture one isolated update to inspect this operation’s actual training values. No update runs merely because you opened this stage.</p>;
}
