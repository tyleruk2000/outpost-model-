/**
 * The timeline's views other than the map, each showing the frame of the step on the
 * scrubber: one head's attention from one token of a prompt, the surprise of a passage,
 * the sample written at the evaluation nearest the step, and every step's figures in a
 * table (the views' text alternative).
 *
 * Everything shown for a step is what the server read from that step's file; a step
 * not read yet, or whose file could not be opened, says so in its place.
 */

import { Explained } from "../../components/ControlHelp";
import { type FormEvent, memo, useId, useMemo, useState } from "react";
import type { RunLossEval } from "../../api/types";
import { formatCount, formatProbability } from "../../components/format";
import { HeatLegend, Heatmap, stepOf } from "../../components/Heatmap";
import { LineChart } from "../../components/LineChart";
import { ReproduceThis } from "../../components/ReproduceThis";
import { TableScroll } from "../../components/TableScroll";
import { exactText, type TokenShade, TokenStrip, visibleText } from "../../components/TokenStrip";
import { formatFit } from "./TimelineMap";
import { type AttentionFrame, type AttentionMeta, type MapFrame, nearestStep, type SurpriseFrame, type SurpriseMeta } from "./timelineHelpers";

const nats = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** A value in nats, to two places: "2.31". */
export function formatNats(value: number): string {
  return nats.format(value);
}

/** Attention weights are shares of 1. */
const SHARE: [number, number] = [0, 1];

export const AFTER = "after the chosen token: it cannot look here";
export const NOTHING_BEFORE = "nothing to predict from: no token came before it";

/** Why a step has no frame in a view: not read yet, or its file could not be opened. */
function Absent({ step, missing, what }: { step: number; missing: boolean; what: string }) {
  return (
    <p className="timeline__note" role="status">
      {missing ? `Step ${formatCount(step)}'s file could not be opened, so it has no ${what}.` : `The ${what} of step ${formatCount(step)} has not been read yet.`}
    </p>
  );
}

// ---------------------------------------------------------------- attention

/** Each token shaded by how much the chosen one looks at it; the tokens after it have no share. */
export function attentionShades(row: number[], position: number): TokenShade[] {
  return row.map((weight, index) =>
    index > position ? { step: null, note: AFTER } : { step: stepOf(weight, SHARE, "sqrt"), note: `${formatProbability(weight)} of the attention` },
  );
}

/** The indexes of the largest weights, largest first. */
function strongest(row: number[], count: number): number[] {
  return row
    .map((weight, index) => ({ weight, index }))
    .filter((entry) => entry.weight > 0)
    .sort((a, b) => b.weight - a.weight || a.index - b.index)
    .slice(0, count)
    .map((entry) => entry.index);
}

export interface AttentionViewProps {
  snippetRunId: string | null;
  meta: AttentionMeta;
  frames: { step: number; frame: AttentionFrame }[];
  step: number;
  missing: boolean;
  onPosition: (position: number) => void;
  onStep: (step: number) => void;
}

export const AttentionView = memo(function AttentionView({ snippetRunId, meta, frames, step, missing, onPosition, onStep }: AttentionViewProps) {
  const { tokens, position, uniform_entropy: uniform } = meta;
  const at = frames.find((one) => one.step === step);
  const upTo = meta.visible_positions;
  const labels = useMemo(() => tokens.slice(0, upTo).map((token) => visibleText(token.text) || "∅"), [tokens, upTo]);
  const values = useMemo(() => frames.map(({ frame }) => frame.row.slice(0, upTo)), [frames, upTo]);
  const rowLabels = useMemo(() => frames.map((one) => `step ${formatCount(one.step)}`), [frames]);
  const selected = useMemo(() => ({ row: frames.findIndex((one) => one.step === step) }), [frames, step]);
  const series = useMemo(() => [{ name: "Entropy of the row", points: frames.map(({ step: x, frame }) => ({ x, y: frame.entropy })), dots: true }], [frames]);
  const references = useMemo(() => [{ y: uniform, label: "spread evenly" }], [uniform]);
  const markers = useMemo(() => [{ x: step, label: `step ${formatCount(step)}` }], [step]);
  const shades = useMemo(() => (at ? attentionShades(at.frame.row, upTo - 1) : undefined), [at, upTo]);
  const chosen = tokens[position];
  const looks = at
    ? strongest(at.frame.row, 3)
        .map((index) => `${index === position ? "itself" : exactText(tokens[index]?.text ?? "")} (token ${index + 1}) ${formatProbability(at.frame.row[index] ?? 0)}`)
        .join(", ")
    : "";

  return (
    <div className="timeline-view">
      <p className="timeline__note">Choose the token that looks (it starts as the last); the shading is the step's attention from it.</p>
      <TokenStrip tokens={tokens} selected={position} onSelect={onPosition} explain="runs.timeline.looking_token" shades={shades} label="The prompt: choose the token whose attention to follow" showIds={false} />
      <HeatLegend domain={SHARE} curve="sqrt" format={formatProbability} caption="of the token's attention" />
      {at ? (
        <p className="timeline__figures" aria-live="polite">
          Step <span className="num">{formatCount(step)}</span>: token {position + 1} <code>{exactText(chosen?.text ?? "")}</code> looks most at {looks || "nothing"}. Entropy{" "}
          <span className="num">{formatNats(at.frame.entropy)}</span> nats (one token alone is 0; spread evenly over all {upTo} is{" "}
          <span className="num">{formatNats(uniform)}</span>).
        </p>
      ) : (
        <Absent step={step} missing={missing} what="attention" />
      )}
      {at && snippetRunId ? (
        <ReproduceThis
          name="timeline"
          request={{ run_id: snippetRunId, step, steps: [step], ids: tokens.map((token) => token.id), position, layer: meta.layer, head: meta.head }}
        />
      ) : null}
      {frames.length > 0 ? (
        <>
          <h3 className="timeline__subtitle">Every step's row</h3>
          <p className="timeline__note">One row per step, earliest at the top: where the token looks, as the head learns. The step shown is outlined; click a row to go to it.</p>
          <Heatmap
            values={values}
            rowLabels={rowLabels}
            colLabels={labels}
            domain={SHARE}
            curve="sqrt"
            selected={selected}
            label={`Attention from token ${position + 1} at every step read`}
            onSelect={(cell) => {
              const row = frames[cell.row];
              if (row) onStep(row.step);
            }}
            formatValue={formatProbability}
            legendCaption="of the token's attention"
            maxCell={24}
          />
          <h3 className="timeline__subtitle">How spread out it is</h3>
          <LineChart series={series} xLabel="Step" yLabel="Entropy (nats)" markers={markers} references={references} height={180} formatY={formatNats} />
        </>
      ) : null}
    </div>
  );
});

// ---------------------------------------------------------------- surprise

/** The top of the surprise scale over every frame read: the uniform level or the largest loss, so a colour means the same at every step. */
export function surpriseTop(frames: { frame: SurpriseFrame }[], uniform: number): number {
  let top = uniform;
  for (const { frame } of frames) for (const loss of frame.losses) if (loss !== null && loss > top) top = loss;
  return top > 0 ? top : 1;
}

export function surpriseShades(losses: (number | null)[], top: number): TokenShade[] {
  return losses.map((loss) =>
    loss === null ? { step: null, note: NOTHING_BEFORE } : { step: stepOf(loss, [0, top]), note: `surprise ${formatNats(loss)} nats, probability ${formatProbability(Math.exp(-loss))}` },
  );
}

export interface SurpriseViewProps {
  snippetRunId: string | null;
  meta: SurpriseMeta;
  frames: { step: number; frame: SurpriseFrame }[];
  step: number;
  missing: boolean;
}

export const SurpriseView = memo(function SurpriseView({ snippetRunId, meta, frames, step, missing }: SurpriseViewProps) {
  const at = frames.find((one) => one.step === step);
  const top = useMemo(() => surpriseTop(frames, meta.uniform_loss), [frames, meta.uniform_loss]);
  const shades = useMemo(() => (at ? surpriseShades(at.frame.losses, top) : undefined), [at, top]);
  const series = useMemo(
    () => [{ name: "Mean surprise", points: frames.flatMap(({ step: x, frame }) => (frame.mean === null ? [] : [{ x, y: frame.mean }])), dots: true }],
    [frames],
  );
  const references = useMemo(() => [{ y: meta.uniform_loss, label: "Uniform guess, ln V" }], [meta.uniform_loss]);
  const markers = useMemo(() => [{ x: step, label: `step ${formatCount(step)}` }], [step]);
  const marks = useMemo(() => Object.fromEntries(meta.unknown.map((index) => [index, "unknown" as const])), [meta.unknown]);
  return (
    <div className="timeline-view">
      {at ? (
        <p className="timeline__figures" aria-live="polite">
          Step <span className="num">{formatCount(step)}</span>: mean surprise{" "}
          <span className="num">{at.frame.mean === null ? "none" : formatNats(at.frame.mean)}</span> nats over {formatCount(meta.tokens.length - 1)} predicted tokens.
          Equal probabilities across the vocabulary give a reference of <span className="num">{formatNats(meta.uniform_loss)}</span> nats.
        </p>
      ) : (
        <Absent step={step} missing={missing} what="surprise" />
      )}
      <TokenStrip tokens={meta.tokens} shades={shades} marks={marks} label="The passage, each token shaded by its surprise at this step" showIds={false} />
      <HeatLegend domain={[0, top]} format={formatNats} caption="nats of surprise: the same scale at every step" />
      {at && at.frame.mean !== null && snippetRunId ? (
        <ReproduceThis name="surprise" request={{ run_id: snippetRunId, step, ids: meta.tokens.map((token) => token.id) }} />
      ) : null}
      {frames.length > 0 ? (
        <LineChart series={series} xLabel="Step" yLabel="Mean surprise (nats)" markers={markers} references={references} height={180} formatY={formatNats} />
      ) : null}
    </div>
  );
});

export interface PassageFormProps {
  /** The passage being shown. */
  passage: string;
  /** The opening of the run's training text, when its dataset is still here. */
  preview: string | null;
  onPassage: (text: string) => void;
}

/** The passage to score at every step: the training text's opening, or one's own. */
export function PassageForm({ passage, preview, onPassage }: PassageFormProps) {
  const [draft, setDraft] = useState(passage);
  const noteId = useId();
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (draft !== "") onPassage(draft);
  };
  return (
    <form className="timeline-form" onSubmit={submit}>
      <Explained id="runs.timeline.passage">
        {control => <label className="field">
          <span className="field__label">Passage</span>
          <textarea {...control} className="field__input field__input--mono timeline-form__box" rows={3} value={draft} spellCheck={false}
            aria-describedby={`${control["aria-describedby"]} ${noteId}`} onChange={(event) => setDraft(event.target.value)} />
        </label>}
      </Explained>
      <div className="timeline-form__actions">
        <Explained action="runs.timeline.score">
          {control => <button {...control} type="submit" className="button" disabled={draft === "" || draft === passage}>
            Score at every step
          </button>}
        </Explained>
        {preview && passage !== preview ? (
          <Explained action="runs.timeline.use_opening">
          {control => <button
            {...control}
            type="button"
            className="button"
            onClick={() => {
              setDraft(preview);
              onPassage(preview);
            }}
          >
            Use the training text's opening
          </button>}
          </Explained>
        ) : null}
      </div>
      <p className="timeline__note" id={noteId}>
        {preview ? "It starts with the opening of the run's training text. " : ""}Up to 512 tokens: every step reads the whole passage.
      </p>
    </form>
  );
}

// ---------------------------------------------------------------- the sample

export interface SampleAtStepProps {
  runId: string;
  evals: RunLossEval[];
  step: number;
  prompt: string;
}

/** The sample written at the evaluation nearest `step`. */
export function SampleAtStep({ runId, evals, step, prompt }: SampleAtStepProps) {
  const index = nearestStep(
    evals.map((row) => row.step),
    step,
  );
  const row = evals[index];
  if (!row) return <p className="timeline__note">The run has not written a sample yet: the first comes with the first evaluation.</p>;
  return (
    <div className="timeline-view">
      <p className="timeline__figures">
        Written at the evaluation at step <span className="num">{formatCount(row.step)}</span>
        {row.step === step ? "" : <>, the nearest to step {formatCount(step)}</>}, continuing <code>{exactText(prompt)}</code>.
      </p>
      <pre className="sample__text">{row.sample}</pre>
      <ReproduceThis name="saved_sample" request={{ run_id: runId, step: row.step }} />
    </div>
  );
}

// ---------------------------------------------------------------- the figures

export interface FiguresProps {
  steps: number[];
  step: number;
  attention: Record<number, AttentionFrame>;
  map: Record<number, MapFrame>;
  surprise: Record<number, SurpriseFrame>;
  onStep: (step: number) => void;
}

/** Every step read, in figures: the views' text alternative. */
export const Figures = memo(function Figures({ steps, step, attention, map, surprise, onStep }: FiguresProps) {
  const dash = "–";
  return (
    <TableScroll label="Every step in figures">
      <table className="data-table timeline-table">
        <caption className="visually-hidden">Every step read, in figures: mean surprise, the attention row's entropy, and the map's fit and spread</caption>
        <thead>
          <tr>
            <th scope="col" className="data-table__num">
              Step
            </th>
            <th scope="col" className="data-table__num">
              Mean surprise (nats)
            </th>
            <th scope="col" className="data-table__num">
              Attention entropy (nats)
            </th>
            <th scope="col" className="data-table__num">
              Map fit
            </th>
            <th scope="col" className="data-table__num">
              Map spread shown
            </th>
          </tr>
        </thead>
        <tbody>
          {steps.map((at) => {
            const loss = surprise[at]?.mean;
            const entropy = attention[at]?.entropy;
            const frame = map[at];
            return (
              <tr key={at} aria-current={at === step ? "true" : undefined} className={at === step ? "timeline-table__current" : undefined}>
                <th scope="row" className="data-table__num">
                  <button type="button" className="timeline-table__step num" data-no-explain="selection" onClick={() => onStep(at)} aria-label={`Show step ${formatCount(at)}`}>
                    {formatCount(at)}
                  </button>
                </th>
                <td className="data-table__num">{loss == null ? dash : formatNats(loss)}</td>
                <td className="data-table__num">{entropy === undefined ? dash : formatNats(entropy)}</td>
                <td className="data-table__num">{frame ? formatFit(frame.fit) : dash}</td>
                <td className="data-table__num">{frame ? formatProbability(frame.explained) : dash}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </TableScroll>
  );
});
