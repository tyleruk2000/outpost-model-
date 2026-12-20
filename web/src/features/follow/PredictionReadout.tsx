import { TableScroll } from "../../components/TableScroll";
import { visibleText } from "../../components/TokenStrip";
import { formatValue } from "../../components/chart";
import { formatCount, formatProbability } from "../../components/format";
import type { Prediction } from "../microscope/debugger/debuggerApi";
import type { Piece } from "../microscope/prompt/promptApi";
import type { Lesson } from "./session";
import { candidateNamer, unnamedReason, useLessonVocabulary, type CandidateName } from "./candidates";

export function pieceDisplay(piece: Piece): string {
  if (piece.kind === "unknown") return "Unknown token";
  if (piece.kind === "partial_utf8") return `Bytes ${piece.bytes_hex ?? "unavailable"}`;
  return visibleText(piece.text) || "∅";
}

/** A candidate's ID, then its piece as code or its name in words; the ID alone when it cannot be named. */
function Candidate({ id, name, target }: { id: number; name?: CandidateName; target: boolean }) {
  // The spaces keep the accessible name readable ("ID 2 space Target"); the flex gap spaces them on screen.
  return <span className="follow-prediction-piece"><span>ID {id}</span>{name && <>{" "}{name.literal ? <code>{name.text}</code> : <span>{name.text}</span>}</>}
    {target && <>{" "}<small className="follow-target-label">Target</small></>}</span>;
}

function PredictionBar({ value, limit, signed, target }: { value: number; limit: number; signed: boolean; target: boolean }) {
  const width = (signed ? 50 : 100) * Math.abs(value) / limit;
  return <svg className="follow-value-bar" viewBox="0 0 100 12" preserveAspectRatio="none" aria-hidden="true">
    {signed && <line x1="50" x2="50" y1="0" y2="12" stroke="var(--ink-2)" vectorEffect="non-scaling-stroke" />}
    <rect x={signed ? 50 - (value < 0 ? width : 0) : 0} y="2" width={width} height="8"
      fill={target ? "var(--series-2)" : value < 0 ? "var(--diverge-neg-4)" : "var(--series-1)"} />
  </svg>;
}

function SoftmaxExample({ target, scores, chance }: { target: number; scores: readonly number[]; chance: number }) {
  const maximum = scores.reduce((largest, score) => Math.max(largest, score), Number.NEGATIVE_INFINITY);
  const numerator = Math.exp(scores[target]! - maximum);
  const total = scores.reduce((sum, score) => sum + Math.exp(score - maximum), 0);
  return <details><summary>Work out the chance for target ID {target}</summary>
    <p>Subtract the largest score from every score, then raise e to each result. Divide the target’s result by the sum of them all.</p>
    <ol className="follow-arithmetic-flow" aria-label="Softmax calculation for the target">
      <li><span>Target raw score</span><strong>{formatValue(scores[target]!)}</strong></li>
      <li><span>Subtract largest score</span><strong>{formatValue(scores[target]! - maximum)}</strong></li>
      <li><span>Exponentiate</span><strong>{formatValue(numerator)}</strong></li>
      <li><span>Divide by {formatValue(total)}</span><strong>{formatProbability(numerator / total)}</strong></li>
      <li><span>Returned chance</span><strong>{formatProbability(chance)}</strong></li>
    </ol>
    <p>The worked example uses browser arithmetic. The last value is from the model calculation.</p>
  </details>;
}

export function PredictionChange({ before, after, dropout, name, unnamed, technical = false }: {
  before: Prediction; after: Prediction; dropout: number; name: (id: number) => CandidateName | undefined;
  unnamed?: string | null; technical?: boolean;
}) {
  const top = (prediction: Prediction) => prediction.probabilities.map((chance, id) => ({ chance, id }))
    .sort((a, b) => b.chance - a.chance || a.id - b.id).slice(0, 4).map(entry => entry.id);
  const ids = [...new Set([...top(after), ...top(before), after.target])];
  const maximum = Math.max(...ids.flatMap(id => [before.probabilities[id]!, after.probabilities[id]!])) || 1;
  const caption = "Chances for the same input before and after the update";
  return <div className="follow-prediction">
    <p>Bars share one scale, from 0% to {formatProbability(maximum)}. The chart includes the leading tokens from both calculations and the target.</p>
    {dropout > 0 && <p>Dropout also changed. The first calculation used training dropout. The evaluation used updated weights with dropout off.</p>}
    {unnamed && ids.some(id => !name(id)) && <p>{unnamed}</p>}
    <TableScroll label={caption}><table className="data-table follow-probabilities"><caption>{caption}</caption>
      <thead><tr><th scope="col">Token</th><th scope="col" className="follow-bar-column">Before · training</th><th scope="col" className="follow-bar-column">After · evaluation</th></tr></thead>
      <tbody>{ids.map(id => {
        const target = id === after.target;
        return <tr key={id} data-target={target}>
          <th scope="row"><Candidate id={id} name={name(id)} target={target} /></th>
          {[before, after].map((prediction, column) => <td key={column}>
            {formatProbability(prediction.probabilities[id]!)}
            <PredictionBar value={prediction.probabilities[id]!} limit={maximum} signed={false} target={target} />
          </td>)}
        </tr>;
      })}</tbody>
    </table></TableScroll>
    <details open={technical}><summary>Exact before and after values</summary>
      <TableScroll label="Exact before and after prediction values"><table className="data-table">
        <caption>Exact scores and probabilities (0–1)</caption>
        <thead><tr><th scope="col">Token ID</th><th scope="col">Score before</th><th scope="col">Chance before</th>
          <th scope="col">Score after</th><th scope="col">Chance after</th></tr></thead>
        <tbody>{ids.map(id => <tr key={id}><th scope="row">{id}</th><td>{String(before.logits[id])}</td><td>{String(before.probabilities[id])}</td>
          <td>{String(after.logits[id])}</td><td>{String(after.probabilities[id])}</td></tr>)}</tbody>
      </table></TableScroll>
    </details>
  </div>;
}

export function PredictionInputs({ lesson, batchAverage = false }: { lesson: Lesson; batchAverage?: boolean }) {
  const record = lesson.capture?.record;
  const prompt = lesson.prompt;
  const mask = record ? record.build.use_causal_mask : prompt?.primary.source.architecture.use_causal_mask;
  if (mask !== false) return null;
  if (batchAverage) {
    if (!record?.prepare.batch.inputs.some(row => row.length > 1)) return null;
    return <p>The mask that blocks later positions is off. The batch average includes positions that can read their expected next token from later in their input row.</p>;
  }
  const hasLaterPiece = record ? record.prepare.batch.inputs[record.probe.batch_row]?.[record.probe.position + 1] !== undefined
    : prompt && prompt.input.position + 1 < prompt.input.ids.length;
  if (!hasLaterPiece) return null;
  return <p>The mask that blocks later positions is off. This calculation can read later input tokens, including the expected next token.</p>;
}

export function PredictionReadout({ lesson, logits, canCapture = true }: { lesson: Lesson; logits: boolean; canCapture?: boolean }) {
  const recorded = lesson.capture?.record;
  const observed = lesson.prompt?.primary.evidence;
  const evaluation = observed?.kind === "prediction" ? observed : undefined;
  const values = recorded?.prediction ?? evaluation;
  const row = lesson.targets.rows[lesson.row]!;
  const known = [...row.pieces, ...(evaluation?.top ?? [])];
  const target = recorded?.prediction.target ?? row.targets[lesson.position];
  const entries = values ? values.logits.map((score, id) => ({ id, score, chance: values.probabilities[id]! })) : [];
  const ranking = [...entries].sort((a, b) => logits ? b.score - a.score || a.id - b.id : b.chance - a.chance || a.id - b.id);
  const shown = ranking.slice(0, 8);
  if (target !== undefined && entries[target] && !shown.some(entry => entry.id === target)) shown.push(entries[target]);
  // The whole vocabulary is read only when a candidate shown is named by neither the window nor the prediction.
  const needsVocabulary = shown.some(entry => !known.some(piece => piece.id === entry.id));
  const vocabulary = useLessonVocabulary(lesson.targets.tokeniser, needsVocabulary);
  if (!values) return <p>Calculate a prediction{canCapture && " or capture an update"} to see the actual scores here.</p>;
  const name = candidateNamer(known, vocabulary, lesson.targets.tokeniser.type);
  const limit = Math.max(...shown.map(entry => logits ? Math.abs(entry.score) : entry.chance)) || 1;
  const caption = logits ? "Raw output scores" : "Next-token probabilities";
  return <div className="follow-prediction">
    <p><strong>{recorded ? "Recorded training prediction" : "Reconstructed evaluation prediction"}</strong></p>
    <PredictionInputs lesson={lesson} />
    <p>{logits ? "The output projection gives one signed score to every vocabulary ID." :
      `To get chances, compare all ${formatCount(entries.length)} scores with softmax. The full set of chances adds up to 100%.`}</p>
    {shown.length < entries.length && <p>Showing the top eight and the actual next token. The full vocabulary is used to calculate the chances.</p>}
    {shown.some(entry => !name(entry.id)) && <p>{unnamedReason(vocabulary)}</p>}
    <TableScroll label={caption}><table className="data-table follow-probabilities">
      <caption>{caption}</caption>
      <thead><tr><th scope="col">Token</th><th scope="col">Score</th><th scope="col">Chance</th>
        <th scope="col" className="follow-bar-column">{logits ? "Score scale" : "Chance scale"}</th></tr>
        <tr aria-hidden="true"><td colSpan={3} /><td><div className="follow-bar-ends">
          <small>{logits ? `−${formatValue(limit)}` : "0%"}</small>{logits && <small>0</small>}
          <small>{logits ? `+${formatValue(limit)}` : formatProbability(limit)}</small>
        </div></td></tr>
      </thead>
      <tbody>{shown.map(({ id, score, chance }) => {
        return <tr key={id} data-target={id === target}>
          <th scope="row"><Candidate id={id} name={name(id)} target={id === target} /></th>
          <td>{formatValue(score)}</td><td>{formatProbability(chance)}</td>
          <td><PredictionBar value={logits ? score : chance} limit={limit} signed={logits} target={id === target} /></td>
        </tr>;
      })}</tbody>
    </table></TableScroll>
    {!logits && target !== undefined && entries[target] && <SoftmaxExample target={target} scores={values.logits} chance={entries[target].chance} />}
    <details open={lesson.depth !== "beginner"}><summary>Exact displayed scores and probabilities</summary>
      <TableScroll label="Exact displayed scores and probabilities"><table className="data-table">
        <caption>Exact values for the charted IDs</caption>
        <thead><tr><th scope="col">Token ID</th><th scope="col">Score</th><th scope="col">Probability (0–1)</th></tr></thead>
        <tbody>{shown.map(entry => <tr key={entry.id}>
          <th scope="row">{entry.id}</th><td>{String(entry.score)}</td><td>{String(entry.chance)}</td>
        </tr>)}</tbody>
      </table></TableScroll>
    </details>
  </div>;
}
