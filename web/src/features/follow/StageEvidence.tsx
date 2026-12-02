import { Link } from "react-router";
import { Heatmap } from "../../components/Heatmap";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip } from "../../components/TokenStrip";
import { formatValue } from "../../components/chart";
import { formatCount, formatProbability } from "../../components/format";
import { TargetReadout } from "../microscope/targets/TargetReadout";
import { CaptureStageData } from "../microscope/debugger/CapturedReplay";
import { piecesForStrip } from "../microscope/prompt/promptPieces";
import type { TargetRow } from "../microscope/targets/targetsApi";
import { ArithmeticReadout } from "./ArithmeticReadout";
import { ArchitectureEvidence } from "./ArchitectureEvidence";
import { pieceDisplay, PredictionChange, PredictionReadout } from "./PredictionReadout";
import { selectLessonInput, type Lesson } from "./session";

function Vectors({ series, technical }: { series: Array<{ label: string; values: readonly number[] }>; technical: boolean }) {
  const width = series[0]?.values.length ?? 0;
  const labels = series.map(row => row.label);
  const title = labels.length === 1 ? labels[0]! : "Adding token and position vectors";
  return <div className="follow-prediction">
    <Heatmap label={title} values={series.map(row => [...row.values])} rowLabels={labels}
      colLabels={Array.from({ length: width }, (_, index) => `Feature ${index}`)}
      scale="diverging" onlyZeroNeutral rowHeight={30} strongest={0} drawLabels={width <= 12 && labels.every(label => label.length < 20)} />
    <details open={technical}><summary>Exact vector values</summary>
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
  const caption = vocabulary ? "Dictionary entries used here" : "Stored piece sequence";
  return <>
    <TokenStrip tokens={row.pieces} {...piecesForStrip(row.pieces)} label="Saved example pieces" />
    <p>{vocabulary ? "Matching pieces point to the same dictionary ID." : "Read the blocks in order. The last piece supplies the final target."}
      {" "}␣ space · ↵ line break · ⇥ tab</p>
    <TableScroll label={caption}><table className="data-table follow-piece-table"><caption>{caption}</caption>
      <thead>{vocabulary ? <tr><th scope="col">ID</th><th scope="col">Piece</th><th scope="col">Uses here</th></tr> :
        <tr><th scope="col">Window position</th><th scope="col">Piece</th><th scope="col">ID</th><th scope="col">Role</th></tr>}</thead>
      <tbody>{vocabulary ? unique.map(piece => <tr key={piece.id}>
        <th scope="row">{piece.id}</th><td><code>{pieceDisplay(piece)}</code></td><td>{uses.get(piece.id)}</td></tr>) :
        row.pieces.map((piece, index) => <tr key={index} data-target={index === row.inputs.length}>
          <th scope="row">{index}</th><td><code>{pieceDisplay(piece)}</code></td><td>{piece.id}</td>
          <td>{index === row.inputs.length ? "Final target" : "Input"}</td></tr>)}</tbody>
    </table></TableScroll>
  </>;
}
export function StageEvidence({ lesson }: { lesson: Lesson }) {
  const { stage, targets, observation, capture, prompt } = lesson;
  const model = observation.manifest; const row = targets.rows[lesson.row]!;
  const record = capture?.record;
  const technical = lesson.depth !== "beginner";
  const capturedStages: Record<number, number> = { 8: 2, 12: 4, 13: 5, 14: 6, 15: 7 };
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
  if (record && stage === 16) return <>
    <p>Evaluation after the update averaged <strong>{formatValue(record.evaluation.mean_nats)} nats per token</strong>.</p>
    <PredictionChange before={record.prediction} after={record.evaluation.prediction} dropout={record.build.dropout}
      pieces={row.pieces} technical={technical} />
  </>;
  if (record && capturedStages[stage] !== undefined) return <CaptureStageData record={record} index={capturedStages[stage]!} />;
  if (stage === 0 || stage === 1) return <>
    <h3>The saved example we can verify</h3><pre>{row.decoded_text}</pre>
    <p>This decodes the displayed stored IDs, including the final target. It is a window in prepared training text, not necessarily a complete sentence.</p>
    <dl><dt>Dataset</dt><dd>{targets.dataset?.id ?? "Original dataset identity unavailable"}</dd>
      <dt>Source position</dt><dd>Training token offset {row.stream_start ?? "unavailable"}</dd>
      <dt>What was checked</dt><dd>The saved vocabulary and recorded encoded stream.</dd></dl>
    <p>Original source text and its exact character positions are not retained in this stream read. They are not reconstructed from the model’s weights.</p>
    {targets.dataset && <Link to={`/datasets/${targets.dataset.id}?view=data`}>Inspect the saved dataset and preparation record</Link>}
  </>;
  if (stage === 2 || stage === 3) return <>
    <p>This saved {model.tokeniser.type === "char" ? "character" : "byte-pair"} vocabulary has {formatCount(model.architecture.vocab_size)} entries.</p>
    <TokenEvidence row={row} vocabulary={stage === 2} />
    {stage === 2 && <details><summary>Where fitting evidence is kept</summary><p>The tokeniser page shows the saved dictionary and any surviving fitting history.</p></details>}
    <Link to={`/tokenisers/${model.tokeniser.id}`}>Open the saved vocabulary</Link>
  </>;
  if (stage === 4) return <TargetReadout result={targets} selectWindow={() => {}} row={lesson.row} position={lesson.position}
    onRow={row => selectLessonInput({ row, position: 0 })}
    onPosition={position => selectLessonInput({ position })} />;
  if (stage === 5) return <ArchitectureEvidence manifest={model} inputIds={row.inputs} technical={lesson.depth !== "beginner"} />;
  if (stage === 6 || stage === 7) {
    const embedding = record?.embedding;
    const token = embedding?.token_values ?? prompt?.primary.embedding.token;
    const position = embedding?.position_values ?? prompt?.primary.embedding.position;
    const combined = embedding?.before_dropout ?? prompt?.primary.embedding.combined;
    const series = token ? stage === 6 ? [{ label: "Token row", values: token }] : position && combined ? [
      { label: "Token row", values: token }, { label: "Position row", values: position }, { label: "Sum", values: combined },
    ] : [] : [];
    const shown = series[0]?.values.length;
    return shown ? <><p>Selected token ID {row.inputs[lesson.position]}, position {row.column + lesson.position}.
      {" "}{record ? "Captured training lookup." : "Reconstructed evaluation lookup."}
      {" "}Showing {shown} of {model.architecture.n_embd} coordinates.</p>
      {stage === 7 && <p>Top row + middle row = bottom row. The same colour scale applies to all three.</p>}
      <Vectors series={series} technical={lesson.depth !== "beginner"} /></>
      : <p>{stage === 7 && !model.architecture.use_position ? "Position embeddings are switched off in this saved model." : "Calculate the selected prediction or capture an update to reveal the actual lookup values."}</p>;
  }
  if (stage === 10 || stage === 11) return <PredictionReadout lesson={lesson} logits={stage === 10} />;
  if (stage === 17) return <>
    <p>Generation uses the model’s saved step {model.step}. Each chosen piece becomes part of the input for the next decision.</p>
    {lesson.generation ? <><ol className="follow-generation" aria-label="Generated continuation decisions">
      {lesson.generation.steps.map(decision => <li key={decision.index}><small>Decision {decision.index + 1}</small>
        <strong><code>{pieceDisplay(decision.token)}</code></strong><span>ID {decision.token.id} · {formatProbability(decision.selected_base_probability)}</span>
      </li>)}</ol>
      <details open={lesson.depth !== "beginner"}><summary>Exact generation decisions</summary>
        <TableScroll label="Generated decisions"><table className="data-table"><caption>Actual greedy decisions from the named saved model</caption>
          <thead><tr><th scope="col">Decision</th><th scope="col">Input IDs</th><th scope="col">Chosen ID</th><th scope="col">Piece</th><th scope="col">Base probability (0–1)</th></tr></thead>
          <tbody>{lesson.generation.steps.map(decision => <tr key={decision.index}><th scope="row">{decision.index + 1}</th><td>{decision.ids.join(", ")}</td><td>{decision.token.id}</td>
            <td><code>{pieceDisplay(decision.token)}</code></td><td>{decision.selected_base_probability}</td></tr>)}</tbody></table></TableScroll>
      </details></>
      : <p>Choose Generate three pieces to run inference deliberately. Moving to this stage does not generate anything.</p>}
  </>;
  return <p>Capture one isolated update to inspect this operation’s actual training values. No update runs merely because you opened this stage.</p>;
}
