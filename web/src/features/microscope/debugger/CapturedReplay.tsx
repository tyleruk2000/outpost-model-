import { useEffect, useId, useState } from "react";
import { Link } from "react-router";
import { Heatmap } from "../../../components/Heatmap";
import { TableScroll } from "../../../components/TableScroll";
import { guideHref } from "../../../content/guideSlugs";
import type { CapturedStep, CaptureRecord, Prediction } from "./debuggerApi";
import type { Piece } from "../prompt/promptApi";
import { shortPiece } from "../vocabulary";
import { partNumber } from "../../../components/partNumbers";

const stages = [
  ["Prepare the batch", "The training input is a window of token IDs. Each target is the next ID in the saved stream."],
  ["Read the embeddings", "The model looks up a vector for an input token. When positions are enabled, it adds a position vector before dropout."],
  ["Run the transformer", "Attention mixes information from the visible positions into the selected position. The block's output also reflects its residual, normalisation and feed-forward settings."],
  ["Score the next token", "The output projection makes one score for each vocabulary ID. Softmax turns those recorded scores into probabilities."],
  ["Measure the loss", "Cross-entropy uses the probability of the actual next token at every position. Lower loss means more probability went to the true targets in this batch."],
  ["Backpropagate gradients", "A gradient measures how a small change in a parameter would affect this loss. Clipping can shrink all gradients together before the update."],
  ["Apply AdamW", "AdamW uses the gradient and its saved running averages. The update uses the scheduled learning rate and the selected parameter group's weight decay."],
  ["Compare the weights", "Each difference is the weight after this isolated update minus the value at the same coordinate in the saved model."],
  ["Check the same input", "This separate evaluation uses the original batch and the updated weights. Evaluation disables dropout."],
] as const;

const sourceNotes = [
  ["get_batch", "loop.py", "The batch is temporary. The run keeps the token stream and its batch selection state."],
  ["GPT.forward", "gpt.py", "The lookup tables are parameters. The vectors picked from them are temporary."],
  ["CausalSelfAttention.forward", "gpt.py", "This block's output feeds the next block or the output projection. Its activations are temporary."],
  ["GPT.forward", "gpt.py", "The training loss consumes scores for the supplied targets. The displayed probabilities come from those same scores."],
  ["GPT.forward", "gpt.py", "The native training loss is the scalar used by backward. The per-position values explain its contributors."],
  ["compute_gradients", "loop.py", "Backward puts gradients on the temporary model's parameters. The next update uses those gradients after any clipping."],
  ["update_weights", "loop.py", "AdamW updates the temporary weights and its running moments. A training checkpoint can retain both."],
  ["capture_cpu", "model_debugger_capture.py", "The record keeps matching selected cells and differences. The temporary weights are discarded."],
  ["capture_cpu", "model_debugger_capture.py", "The record keeps the evaluation result. Evaluation leaves the updated parameters as they are."],
] as const;
const codeFolder = {
  "gpt.py": "model", "loop.py": "training", "model_debugger_capture.py": "inspect",
} as const;

const lastStage = stages.length - 1;
const replayDelay = 1600;
const exact = (value: number) => Object.is(value, -0) ? "-0" : String(value);
const compact = (value: number) => Number(value.toPrecision(5)).toString();

function formatRecord(value: unknown, indent = ""): string {
  // JSON.stringify normalises -0. The displayed JSON keeps the recorded sign.
  if (Object.is(value, -0)) return "-0";
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  const array = Array.isArray(value);
  const next = indent + "  ";
  const entries = array ? value.map(item => formatRecord(item, next))
    : Object.entries(value).map(([key, item]) => `${JSON.stringify(key)}: ${formatRecord(item, next)}`);
  const [open, close] = array ? ["[", "]"] : ["{", "}"];
  return entries.length ? `${open}\n${next}${entries.join(`,\n${next}`)}\n${indent}${close}` : open + close;
}

function Batch({ record }: { record: CaptureRecord }) {
  const { batch, tokens, displayed_row: row, pieces, decoded_input_and_final_target: decoded } = record.prepare;
  const x = batch.inputs[row] ?? [];
  const y = batch.targets[row] ?? [];
  const start = Math.max(0, Math.min(record.probe.position - 3, x.length - 8));
  const title = `Input and target IDs in batch row ${row}`;
  return <>
    <p>Drawn by {batch.sampling === "epochs" ? `epoch sampling, pass ${batch.epoch}` : "random sampling"}.
      The batch has {tokens[0]} rows of {tokens[1]} input positions. Row {row} starts at split token {batch.starts[row]}.</p>
    <p>Decoded input and final target</p>
    <pre className="debugger-decoded">{decoded}</pre>
    <TableScroll label={title}>
      <table className="data-table">
        <caption className="visually-hidden">{title}</caption>
        <thead><tr><th scope="col">Position</th><th scope="col">Input</th><th scope="col">Target</th></tr></thead>
        <tbody>{x.slice(start, start + 8).map((input, index) => {
          const position = start + index;
          return <tr key={position} aria-current={position === record.probe.position ? "true" : undefined}>
            <th scope="row">{position}</th>
            <td>{input} · <code>{JSON.stringify(pieces[position])}</code></td>
            <td>{y[position]} · <code>{JSON.stringify(pieces[position + 1])}</code></td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
  </>;
}

type Vector = readonly number[];
type Series = readonly [label: string, values: Vector];
function VectorGrid({ label, series, axis, start = 0, signed = true }: {
  label: string; series: Series[]; axis: string; start?: number; signed?: boolean;
}) {
  const labels = Array.from({ length: series[0]?.[1].length ?? 0 }, (_, index) => `${axis} ${start + index}`);
  const rows = series.map(([name]) => name);
  return <div>
    <p>{label}. Rows from top to bottom: {rows.join(", ")}.</p>
    <Heatmap label={label} scale={signed ? "diverging" : "sequential"} onlyZeroNeutral
      values={series.map(([, values]) => [...values])} rowLabels={rows} colLabels={labels}
      drawLabels={false} strongest={0} rowHeight={22} formatValue={exact} formatLegendValue={compact} />
  </div>;
}

function Predictions({ prediction, title, pieces }: { prediction: Prediction; title: string; pieces?: readonly Piece[] }) {
  const named = (id: number) => pieces?.[id] ? shortPiece(pieces[id]!, 12) : undefined;
  const target = named(prediction.target);
  const top = prediction.probabilities.map((chance, id) => ({ id, chance }))
    .sort((left, right) => right.chance - left.chance || left.id - right.id).slice(0, 5);
  if (!top.some(({ id }) => id === prediction.target)) top.push({ id: prediction.target, chance: prediction.target_probability });
  const maximum = top[0]?.chance || 1;
  return <>
    <p>The target is ID <strong>{prediction.target}</strong>{target && <>, the token <strong>“{target}”</strong></>}.
      {" "}Its probability is <strong>{compact(prediction.target_probability)}</strong>.</p>
    {!pieces && <p>The save’s vocabulary could not be read, so these IDs are shown without their text. Capture again to try once more.</p>}
    <div>
      <h4>{title}</h4>
      <p>The full bar is the largest measured probability, {compact(maximum)}.</p>
      <ul className="debugger-probabilities" aria-label={title}>
        {top.map(({ id, chance }) => <li key={id}>
          <span>ID {id}{named(id) !== undefined && <> · <code>{named(id)}</code></>}{id === prediction.target ? " · target" : ""}</span>
          <meter min={0} max={maximum} value={chance} aria-label={`Probability for ID ${id}${named(id) !== undefined ? `, token ${named(id)}` : ""}`} />
          <span>{compact(chance)}</span>
        </li>)}
      </ul>
    </div>
    <details>
      <summary>Exact scores and probabilities</summary>
      <TableScroll label={title}>
        <table className="data-table">
          <caption className="visually-hidden">{title}</caption>
          <thead><tr><th scope="col">Token ID</th><th scope="col">Score</th><th scope="col">Probability</th></tr></thead>
          <tbody>{top.map(({ id, chance }) => <tr key={id}>
            <th scope="row">{id}{named(id) !== undefined && <> · <code>{named(id)}</code></>}{id === prediction.target ? " · target" : ""}</th>
            <td>{exact(prediction.logits[id]!)}</td><td>{exact(chance)}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </>;
}

type WindowSeries = readonly [label: string, values: Vector | null];
function ParameterValues({ record, label, values }: {
  record: CaptureRecord; label: string; values: WindowSeries[];
}) {
  const { row, column, shape, columns } = record.window;
  const vector = shape.length === 1;
  const count = values.find(([, cells]) => cells !== null)?.[1]?.length ?? 0;
  if (count === 0) return null;
  return <TableScroll label={label}>
    <table className="data-table debugger-number-table">
      <caption className="visually-hidden">{label}</caption>
      <thead><tr><th scope="col">{vector ? "Index" : "Row, column"}</th>
        {values.map(([name]) => <th key={name} scope="col">{name}</th>)}</tr></thead>
      <tbody>{Array.from({ length: count }, (_, index) => <tr key={index}>
        <th scope="row">{vector ? column + index : `${row + Math.floor(index / columns)}, ${column + index % columns}`}</th>
        {values.map(([name, cells]) => <td key={name}>{cells?.[index] === undefined ? "Absent" : exact(cells[index])}</td>)}
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

function ParameterMaps({ record, series, sharedScale = false }: {
  record: CaptureRecord; series: Series[]; sharedScale?: boolean;
}) {
  const { row, column, rows, columns, shape } = record.window;
  const maximum = Math.max(...series.flatMap(([, cells]) => cells.map(Math.abs))) || 1;
  return <div className="debugger-parameter-maps">
    {series.map(([name, cells]) => <div key={name}>
      <h4>{name}</h4>
      <Heatmap label={name} scale="diverging" onlyZeroNeutral domain={sharedScale ? [-maximum, maximum] : undefined}
        values={Array.from({ length: rows }, (_, index) => cells.slice(index * columns, (index + 1) * columns))}
        rowLabels={Array.from({ length: rows }, (_, index) => `Row ${row + index}`)}
        colLabels={Array.from({ length: columns }, (_, index) => `${shape.length === 1 ? "Index" : "Column"} ${column + index}`)}
        drawLabels={false} strongest={0} rowHeight={22} formatValue={exact} formatLegendValue={compact} />
    </div>)}
  </div>;
}

export function CaptureStageData({ record, index, pieces }: { record: CaptureRecord; index: number; pieces?: readonly Piece[] }) {
  switch (index) {
    case 0:
      return <Batch record={record} />;
    case 1: {
      const { embedding } = record;
      return <>
        <p>Input token ID {embedding.token_id}. {embedding.position_values ? "The position vector was active." : "The saved build has position embeddings switched off."}</p>
        <VectorGrid label="Embedding values before and after dropout" axis="Feature" series={[
          ["Token lookup", embedding.token_values],
          ...(embedding.position_values ? [["Position lookup", embedding.position_values] as const] : []),
          ["Before dropout", embedding.before_dropout], ["After dropout", embedding.after_dropout],
        ]} />
      </>;
    }
    case 2: {
      const { forward, probe } = record;
      return <>
        <p>Layer {partNumber(probe.layer)}, head {partNumber(probe.head)}, query position {partNumber(probe.position)}.
          Key positions start at {forward.key_start}. Values after attention dropout are the actual inputs to the value mix.</p>
        <p>{record.build.use_causal_mask ? "The mask lets a query see its own position and earlier ones." : "The mask is off, so the query can also see later positions in this input."}</p>
        <VectorGrid label="Attention before and after dropout" axis="Key" start={forward.key_start} signed={false}
          series={[["Before dropout", forward.attention_before_dropout], ["After dropout", forward.attention_after_dropout]]} />
        <VectorGrid label="Selected features entering and leaving the block" axis="Feature"
          series={[["Block input", forward.residual_in], ["Block output", forward.residual_out]]} />
      </>;
    }
    case 3:
      return <Predictions prediction={record.prediction} title="Top recorded training probabilities" pieces={pieces} />;
    case 4:
      return <>
        <p>Mean training loss <strong>{compact(record.loss.mean_nats)} nats per token</strong> over {record.loss.positions} target positions.</p>
        <p>At row {record.probe.batch_row}, position {record.probe.position}, target ID {record.prediction.target} received
          probability {compact(record.prediction.target_probability)}. Its loss is the negative log of that probability:
          {" "}−ln({compact(record.prediction.target_probability)}), recorded as
          {" "}<strong>{compact(record.loss.per_position[record.probe.batch_row]![record.probe.position]!)}</strong>.
          A smaller target probability gives a larger loss. The mean averages these losses across the entire batch.</p>
        <Heatmap label="Training loss by row and position" values={record.loss.per_position.map(row => [...row])}
          rowLabels={record.loss.per_position.map((_, index) => `Batch row ${index}`)}
          colLabels={(record.loss.per_position[0] ?? []).map((_, index) => `Position ${index}`)}
          drawLabels={false} rowHeight={22} strongest={0} formatValue={exact} formatLegendValue={compact} />
      </>;
    case 5: {
      const { gradient } = record;
      return <>
        <p>Combined gradient norm before clipping <strong>{compact(gradient.norm_before)}</strong>.
          {gradient.clipped ? ` The limit was ${gradient.limit} and the actual scale was ${compact(gradient.scale)}.` : " The gradients kept their original scale."}</p>
        {gradient.before && gradient.after ? <>
          <p>Both maps use the same signed scale, so a colour has the same meaning before and after clipping.</p>
          <ParameterMaps record={record} sharedScale series={[
            ["Gradient before clipping", gradient.before], ["Gradient after clipping", gradient.after],
          ]} />
          <details>
            <summary>Exact gradient cells</summary>
            <ParameterValues record={record} label="Gradient cells before and after clipping"
              values={[["Before clipping", gradient.before], ["After clipping", gradient.after]]} />
          </details>
        </>
          : <p>This parameter received no gradient in the captured forward and backward pass.</p>}
      </>;
    }
    case 6: {
      const { optimiser: opt } = record;
      return <>
        <p>Learning rate <strong>{compact(opt.learning_rate)}</strong>. Weight decay <strong>{opt.weight_decay}</strong>.
          {opt.after ? ` The parameter's AdamW counter reached ${opt.after.step}.` : " The optimiser kept this parameter unchanged."}</p>
        {opt.after && <ParameterValues record={record} label="AdamW moment cells"
          values={[["First before", opt.before?.first ?? null], ["First after", opt.after.first],
            ["Second before", opt.before?.second ?? null], ["Second after", opt.after.second]]} />}
        {opt.arithmetic && <details>
          <summary>First selected cell and AdamW arithmetic</summary>
          <p>AdamW coefficients {opt.betas.join(" and ")}. Epsilon {exact(opt.epsilon)} keeps the divisor away from zero.</p>
          <p>Bias-corrected first moment {exact(opt.arithmetic.first_bias_corrected)}. Bias-corrected second moment {exact(opt.arithmetic.second_bias_corrected)}.</p>
          <p>Subtract decay {exact(opt.arithmetic.decayed_term)} and the adaptive term {exact(opt.arithmetic.adaptive_term)}.
            The formula gives {exact(opt.arithmetic.formula_value)}. PyTorch stored {exact(opt.arithmetic.actual_value)} as float32.</p>
        </details>}
      </>;
    }
    case 7:
      return <>
        <p><code>{record.window.name}</code> · {record.weights.changed_cells} changed cells in this window.
          Largest absolute change {compact(record.weights.maximum_absolute_change)}.</p>
        <p>The two weight maps share a signed scale. The separate difference map uses the range of the changes.</p>
        <ParameterMaps record={record} sharedScale series={[["Saved weights", record.weights.before], ["Updated weights", record.weights.after]]} />
        <ParameterMaps record={record} series={[["Weight differences", record.weights.delta]]} />
        <details>
          <summary>Exact weight cells</summary>
          <ParameterValues record={record} label="Weights before and after the update"
            values={[["Before", record.weights.before], ["After", record.weights.after], ["Difference", record.weights.delta]]} />
        </details>
      </>;
    case 8:
      return <>
        <p>Mean evaluation loss after the update <strong>{compact(record.evaluation.mean_nats)} nats per token</strong>.</p>
        {record.build.dropout > 0 && <p>The earlier training loss includes dropout. This evaluation uses the updated weights with dropout switched off, so those two losses reflect both changes.</p>}
        <Predictions prediction={record.evaluation.prediction} title="Top recorded evaluation probabilities" pieces={pieces} />
      </>;
    default:
      return null;
  }
}

export function CapturedReplay({ capture, pieces }: { capture: CapturedStep; pieces?: readonly Piece[] }) {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [showRaw, setShowRaw] = useState(false);
  const title = useId();
  const { record, checksum } = capture;
  const current = stages[index] ?? stages[0];
  const [functionName, file, retained] = sourceNotes[index] ?? sourceNotes[0];

  useEffect(() => {
    if (!playing || index >= lastStage) return;
    const timer = window.setTimeout(() => {
      setIndex(index + 1);
      if (index + 1 === lastStage) setPlaying(false);
    }, replayDelay);
    return () => window.clearTimeout(timer);
  }, [index, playing]);

  function visit(next: number) {
    setPlaying(false);
    setIndex(next);
  }

  return <section className="debugger-replay" aria-label="Training capture replay">
    <p>Captured update <strong>{record.update}</strong> from saved step {record.source.step} on CPU.
      {record.state_policy === "dropout_disabled" ? " Training dropout was disabled." : " Training dropout used the recorded CPU random state."}</p>
    <ol className="debugger-stage-list" aria-label="Captured operations">
      {stages.map(([name], stage) => <li key={name}>
        <button type="button" className="button button--small" data-no-explain="selection" aria-current={stage === index ? "step" : undefined}
          onClick={() => visit(stage)}><span className="debugger-stage-list__number" aria-hidden="true">{stage + 1}</span>{name}</button>
      </li>)}
    </ol>
    <div className="debugger-controls">
      <button type="button" className="button" data-no-explain="selection" disabled={index === 0} onClick={() => visit(index - 1)}>Previous stage</button>
      <button type="button" className="button button--primary" data-no-explain="selection" disabled={index === lastStage} onClick={() => visit(index + 1)}>Next stage</button>
      <button type="button" className="button" data-no-explain="view" onClick={() => {
        if (playing) setPlaying(false);
        else { setIndex(0); setPlaying(true); }
      }}>{playing ? "Pause replay" : "Replay"}</button>
      <span role="status" aria-live="polite">Stage {index + 1} of {stages.length}</span>
    </div>
    <section className="debugger-stage" aria-labelledby={title}>
      <h3 id={title}>{current[0]}</h3>
      <p>{current[1]}</p>
      <CaptureStageData record={record} index={index} pieces={pieces} />
      <details>
        <summary>Where this happens in Python</summary>
        <p>The running lab calls <code>{functionName}</code>. <Link to={`/guides/source/server/modellab/${codeFolder[file]}/${file}`}>Read {file}</Link></p>
        <p>{retained}</p>
      </details>
    </section>
    <details className="debugger-detail" onToggle={event => setShowRaw(event.currentTarget.open)}>
      <summary>Captured data and source</summary>
      <p>Saved revision <code>{record.source.revision}</code></p>
      <p>Capture checksum <code>{checksum}</code></p>
      {showRaw && <pre tabIndex={0} aria-label="Captured frame data">{formatRecord(capture)}</pre>}
    </details>
    <Link to={guideHref("docs/concepts/one-training-step.md")}>Open the one-step training guide</Link>
  </section>;
}
