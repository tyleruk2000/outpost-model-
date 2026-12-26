import { Explained } from "../../components/ControlHelp";
import { GlossedText } from "../../components/GlossedText";
import { VisualReading } from "../../components/VisualReading";
/**
 * The run's step-by-step charts: the loss (with the baseline of a uniform guess), the
 * learning rate, and the speed and gradient norm. Each is memoised on the rows it
 * draws, so evaluations arriving do not redraw the step charts and the other way round.
 */

import { Fragment, memo, useMemo, useState, type MouseEvent, type ReactNode } from "react";
import { Link } from "react-router";
import type { RunEvalRow, RunStepRow } from "../../api/types";
import { formatValue, nearestIndex, type Point } from "../../components/chart";
import { formatCount, formatLearningRate } from "../../components/format";
import { LineChart, type ChartMarker } from "../../components/LineChart";
import { ReproduceThis } from "../../components/ReproduceThis";
import { TableScroll } from "../../components/TableScroll";
import { guideHref } from "../../content/guideSlugs";
import { microscopeSearch, type MicroscopeRoute } from "../microscope/index.paths";
import { formatLoss } from "../../api/runQueries";
import { useNarrowScreen } from "../../components/useNarrowScreen";

export type EvaluationSelection = {
  step: number | undefined;
  format?: MicroscopeRoute["format"];
  select: (step: number) => void;
  open?: (event: MouseEvent<HTMLAnchorElement>, path: string, step: number) => void;
};

export interface LossChartProps {
  steps: RunStepRow[];
  evals: RunEvalRow[];
  checkpoints: number[];
  /** The tokeniser's vocabulary size, for the baseline; null until it is known. */
  vocabSize: number | null;
  /** The run, for "Reproduce this in Python": given only for a model whose evaluations a snippet can repeat. */
  reproduceRunId?: string;
  /** Available checkpoints and snapshots, an empty list for offline weights, or undefined for an older run. */
  savedSteps: number[] | undefined;
  snapshots?: number[];
  selectedMarkers?: ChartMarker[];
  selection?: EvaluationSelection;
  /**
   * Fold the reading key, the full reading, the table of evaluations and the Python
   * check into one disclosure under the chart, so the chart and its verdict come first
   * (the run page). Off, everything shows at once (the microscope's measurements).
   */
  foldDetail?: boolean;
  /** More for the folded disclosure, such as the topic's teaching panel. */
  detail?: ReactNode;
}

/** Describe the evaluation readings and their gap in the same units as the chart. */
export function lossVerdict(evals: RunEvalRow[]): string {
  const measured = evals.filter(row => Number.isFinite(row.train_loss) && Number.isFinite(row.val_loss));
  const last = measured.at(-1);
  if (!last) return "";
  const where = `At step ${formatCount(last.step)} the validation loss is ${formatLoss(last.val_loss)} and the training loss ${formatLoss(last.train_loss)}`;
  const best = measured.reduce((low, row) => row.val_loss < low.val_loss ? row : low, last);
  const gap = last.val_loss - last.train_loss;
  const summary = gap === 0 ? "The measured losses are equal."
    : `Validation is ${formatLoss(Math.abs(gap))} nats per token ${gap > 0 ? "above" : "below"} sampled training loss.`;
  const lowest = last.val_loss > best.val_loss
    ? ` The recorded validation loss was lowest, ${formatLoss(best.val_loss)}, at step ${formatCount(best.step)}.` : "";
  return `${where}. ${summary}${lowest}`;
}

export function selectedLossReading(evals: RunEvalRow[], step: number | undefined): string {
  if (step === undefined) return "Choose a recorded evaluation to compare its practice and held-back readings.";
  const row = evals.find(item => item.step === step && Number.isFinite(item.train_loss) && Number.isFinite(item.val_loss));
  return row ? lossVerdict([row]) : `No evaluation was recorded at step ${formatCount(step)}. Nearby measurements belong to different weights; they are not substituted here.`;
}

export function chartLossReading(evals: RunEvalRow[], step: number | undefined, markers?: ChartMarker[]): string {
  return markers?.length ? markers.map(marker => `${marker.label}: ${selectedLossReading(evals, marker.x)}`).join(" ") : selectedLossReading(evals, step);
}

const EVALUATIONS_PER_PAGE = 8;

function recordedLoss(loss: number | undefined) {
  return loss !== undefined && Number.isFinite(loss) ? formatLoss(loss) : "Not recorded";
}

function LossReadings({ evals, batchLoss, checkpoints, snapshots = [], savedSteps, selectedStep, select }: {
  evals: RunEvalRow[]; batchLoss: Point[]; checkpoints: number[]; snapshots?: number[]; savedSteps: number[];
  selectedStep?: number | undefined; select?: ((step: number) => void) | undefined;
}) {
  const [page, setPage] = useState(0);
  const label = "Recorded evaluations in nats per token";
  if (!evals.length) return <p className="run-chart__note">Evaluations appear here when the run records training and validation loss.</p>;

  const maxPage = Math.ceil(evals.length / EVALUATIONS_PER_PAGE) - 1;
  const currentPage = Math.min(page, maxPage);
  const end = evals.length - currentPage * EVALUATIONS_PER_PAGE;
  const start = Math.max(0, end - EVALUATIONS_PER_PAGE);
  const full = new Set(checkpoints);
  const available = new Set(savedSteps);

  return <div className="run-chart__readings">
    <TableScroll label={label}>
      <table className="data-table teaching-table">
        <caption>{label}</caption>
        <thead><tr><th scope="col">Step</th><th scope="col" className="data-table__num">Update batch</th>
          <th scope="col" className="data-table__num">Sampled training</th><th scope="col" className="data-table__num">Validation</th>
          <th scope="col">Saved weights</th></tr></thead>
        <tbody>{evals.slice(start, end).reverse().map(row => {
          const update = batchLoss[nearestIndex(batchLoss, row.step)];
          return <tr key={row.step}>
            <th scope="row">{select ? <button type="button" className="button button--small" aria-pressed={selectedStep === row.step} data-no-explain="selection"
              onClick={() => select(row.step)}>Step {formatCount(row.step)}</button> : formatCount(row.step)}</th>
            <td className="data-table__num">{recordedLoss(update?.x === row.step ? update.y : undefined)}</td>
            <td className="data-table__num">{recordedLoss(row.train_loss)}</td>
            <td className="data-table__num">{recordedLoss(row.val_loss)}</td>
            <td>{!available.has(row.step) ? "Unavailable" : full.has(row.step)
              ? snapshots.includes(row.step) ? "Checkpoint and snapshot" : "Checkpoint" : "Snapshot"}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    {maxPage > 0 && <div className="run-chart__readings-pager">
      <button className="button button--small" type="button" disabled={currentPage === 0} data-no-explain="paging" onClick={() => setPage(currentPage - 1)}>Newer</button>
      <p role="status">{formatCount(evals.length - end + 1)}–{formatCount(evals.length - start)} of {formatCount(evals.length)} evaluations</p>
      <button className="button button--small" type="button" disabled={currentPage === maxPage} data-no-explain="paging" onClick={() => setPage(currentPage + 1)}>Older</button>
    </div>}
  </div>;
}

export const LossChart = memo(function LossChart({ steps, evals, checkpoints, vocabSize, reproduceRunId, savedSteps = checkpoints,
  snapshots, selectedMarkers, selection, foldDetail = false, detail }: LossChartProps) {
  const [logY, setLogY] = useState(false);
  const [localSelection, setSelection] = useState<{ run?: string; step: number } | null>(null);
  const selected = localSelection?.run === reproduceRunId ? localSelection?.step : undefined;
  const latest = !selection && reproduceRunId ? latestSavedEvaluation(evals, savedSteps, reproduceRunId) : null;
  const step = selection ? selection.step : selected ?? latest?.step;
  const hasEvaluation = step !== undefined && evals.some((row) => row.step === step);
  const requestedFormat = selection?.format;
  const hasSave = step !== undefined && savedSteps.includes(step);
  const full = step !== undefined && checkpoints.includes(step);
  const snapshot = step !== undefined && (snapshots?.includes(step) ?? !full);
  const format = hasSave && requestedFormat !== "invalid"
    ? requestedFormat === "snapshot" ? snapshot ? "snapshot" : undefined
      : full ? "checkpoint" : requestedFormat === undefined ? "snapshot" : undefined
    : undefined;
  const snippetUsesAnotherSave = format === "snapshot" && full;
  const request = reproduceRunId && step !== undefined && hasEvaluation && format && !snippetUsesAnotherSave ? { run_id: reproduceRunId, step } : null;
  const reason = step === undefined ? NOTHING_EVALUATED : snippetUsesAnotherSave
    ? "The Python example opens the full checkpoint when both formats exist at this step. Use Follow or the model diagram to read the selected snapshot."
    : hasEvaluation
    ? `Step ${formatCount(step)} has a recorded evaluation, but its weights are unavailable.`
    : `Step ${formatCount(step)} has no recorded evaluation.`;
  const batchLoss = useMemo(() => steps.map(row => ({ x: row.step, y: row.loss })), [steps]);
  const series = useMemo(
    () => [
      { name: "Update batch loss", points: batchLoss, colour: 1, faint: true },
      { name: "Sampled training loss", points: evals.map((row) => ({ x: row.step, y: row.train_loss })), colour: 1, dots: true },
      { name: "Validation loss on held-back text", points: evals.map((row) => ({ x: row.step, y: row.val_loss })), colour: 2, dots: true },
    ],
    [batchLoss, evals],
  );
  const linked = selection !== undefined;
  const markers = useMemo(() => [
    ...checkpoints.map(x => ({ x, label: "Checkpoint" })),
    ...(linked ? savedSteps.filter(x => !checkpoints.includes(x)).map(x => ({ x, label: "Snapshot" })) : []),
  ], [checkpoints, linked, savedSteps]);
  const activeMarkers = useMemo(() => step === undefined ? selectedMarkers
    : [...(selectedMarkers ?? []), { x: step, label: "Selected step" }], [step, selectedMarkers]);
  // On a wide screen the selected step's links come before the chart, so "Open model diagram" is in the
  // first screen at 1440 x 900; on a phone they follow it, so the chart's top stays in the first screen.
  const narrow = useNarrowScreen(NO_FOCUS_TO_KEEP);
  const select = selection?.select ?? (reproduceRunId ? (value: number) => setSelection({ run: reproduceRunId, step: value }) : undefined);
  const baseline = vocabSize ? Math.log(vocabSize) : null;
  const references = useMemo(() => (baseline === null ? [] : [{ y: baseline, label: `ln ${vocabSize} = ${baseline.toFixed(2)}` }]), [baseline, vocabSize]);
  const verdict = lossVerdict(evals);
  const selectedSave = reproduceRunId && format && step !== undefined
    ? { runId: reproduceRunId, step, format } satisfies MicroscopeRoute : undefined;
  const followPath = selectedSave ? `/learn/follow?${microscopeSearch(selectedSave)}` : undefined;
  const diagramPath = selectedSave ? `/microscope?${microscopeSearch({ ...selectedSave, view: "architecture" })}` : undefined;
  const saveLabel = format === "checkpoint"
    ? step === 0 ? "starting weights · checkpoint" : "checkpoint"
    : format === "snapshot" ? "weights-only snapshot"
      : requestedFormat === "invalid" ? "selected saved format unavailable"
        : requestedFormat ? `selected ${requestedFormat} unavailable` : "no saved weights";

  const readingKey = <>
      <dl className="run-chart__reading-key" aria-label="How to read loss">
        <div><dt>Across → training steps</dt><dd>One step updates the model’s numbers once.</dd></div>
        <div><dt>Lower ↓ smaller prediction penalty</dt><dd>Loss measures the penalty for next-token guesses in <Link to={guideHref("docs/glossary.md", "nat-nats")}>nats</Link> per token: a next token the model gave a chance p costs −ln p nats, so a chance of 1 costs 0. Read separate tests to judge factual accuracy.</dd></div>
        <div><dt>Compare the readings</dt><dd>The faint line is the practice-batch loss before its update. Dots measure sampled practice and held-back text after the updates so far, with dropout off.</dd></div>
      </dl>
    </>;
  const chart = <>
      <LineChart series={series} xLabel="Step" yLabel={selectedMarkers ? "Loss (nats per token)" : "Loss"} logY={logY}
        markers={markers} selectedMarkers={activeMarkers} references={references} height={foldDetail ? 340 : 260}
        onReadX={select} selectedX={selection?.step} readMarkers={linked && savedSteps.length > 0}
        exactReadout={linked} labelMarkers={!linked} formatReading={linked ? formatLoss : undefined} />
    </>;
  const selectedNotes = <>
      {selection && <>
        {step !== undefined && <p className="run-chart__note">
          <strong>Step {formatCount(step)} · {saveLabel}</strong>. {step === 0
            ? "Step 0 is before the first training update."
            : format === "snapshot" ? "Continuing the recorded run needs the optimiser state from a full checkpoint." : null}
        </p>}
        {selectedSave && followPath && diagramPath && <div className="checkpoints__links run-chart__save-links">
          <Link to={followPath} onClick={event => selection.open?.(event, followPath, selectedSave.step)}>Follow a training example at step {step}</Link>
          <Link to={diagramPath} onClick={event => selection.open?.(event, diagramPath, selectedSave.step)}>Open model diagram at step {step}</Link>
        </div>}
        <p className="run-chart__note">Choose a step on the chart or in the table. <a href="#layer-measurements">See the weights and gradients for that step</a>.</p>
      </>}
    </>;
  const reading = <>
      <VisualReading
        what="The penalty for predicting the next token. Giving the actual next token a smaller chance produces a larger penalty."
        how="Left to right follows training updates. Height is the average penalty in nats per token. The legend separates practice-batch, sampled-practice and held-back readings; lower means better on that measured text."
        why="Compare practice with text excluded from weight updates. A widening gap is a reason to investigate whether improvement carries over to unseen examples."
        notice={chartLossReading(evals, step, selectedMarkers)}
        source={<>Recorded measurements for {reproduceRunId ? <>run <code>{reproduceRunId}</code></> : "this run"}. Evaluation uses the saved log’s exact step; markers identify saved model states, not extra tests.</>}
        limits="A lower loss does not prove factual knowledge or good answers. A checkpoint saves weights; an evaluation measures predictions. One can exist without the other, and gaps are not invented measurements."
      />
      <LossReadings evals={evals} batchLoss={batchLoss} checkpoints={checkpoints} snapshots={snapshots} savedSteps={savedSteps}
        selectedStep={step} select={select} />
      <details className="run-chart__detail"><summary>Chart markers and scale</summary><p className="run-chart__note">
        {baseline !== null ? (
          <>
            The dashed line is <code>ln {vocabSize}</code> = {baseline.toFixed(2)}: the loss of a model that gives each of the {vocabSize} tokens the same
            chance. An untrained model is usually near it. Below it means better next-token predictions than uniform guessing on the measured text.{" "}
          </>
        ) : null}
        {linked && markers.length > 0
          ? "Dotted vertical lines mark saved steps. Choose a step to see whether it holds a full checkpoint or just weights. "
          : checkpoints.length > 0 ? "Dotted lines mark checkpoints: saved model weights and training state. " : null}
        For each actual next token, take the negative natural log of the chance the model gave it. The mean of these penalties is the loss in nats per token.{" "}
        {linked ? "The readout and table round loss to three decimal places. " : null}
        Log scale spaces values by ratios. Zero stays in the readout and has no position on a log axis.
      </p></details>
    </>;
  const verdictLine = <>
      {verdict ? <p className="run-chart__note"><GlossedText text={verdict} terms={[["loss", "Loss"], ["validation", "Validation split"], ["nats", "Nat"]]} /></p> : null}
    </>;
  const reproduce = <>
      {reproduceRunId ? <>
        <p className="run-chart__note" aria-live="polite">{request ? `Python uses the recorded evaluation at step ${formatCount(request.step)}. Choose a step in the table or on the chart.` : reason}</p>
        <ReproduceThis name="loss_curve" request={request} emptyReason={reason} />
      </> : null}
    </>;

  return (
    <div className="run-chart">
      <div className="run-chart__header">
        <h2 className="section__title">Loss</h2>
        <Explained id="runs.loss.log_scale">
          {control => <label className="run-chart__toggle">
            <input {...control} type="checkbox" checked={logY} onChange={(event) => setLogY(event.target.checked)} />
            Log scale
          </label>}
        </Explained>
      </div>
      {foldDetail ? <>
        {/* Keyed, so crossing the width moves the chart instead of mounting a new one (its state and focus stay). */}
        {narrow
          ? [<Fragment key="chart">{chart}</Fragment>, <Fragment key="notes">{selectedNotes}</Fragment>]
          : [<Fragment key="notes">{selectedNotes}</Fragment>, <Fragment key="chart">{chart}</Fragment>]}
        {verdictLine}
        <details className="run-chart__more">
          <summary>Read this chart: what its lines mean, every recorded evaluation, and a Python check</summary>
          <div className="run-chart__more-body">
            {readingKey}
            {reading}
            {reproduce}
            {detail}
          </div>
        </details>
      </> : <>
        {readingKey}
        {chart}
        {selectedNotes}
        {reading}
        {verdictLine}
        {reproduce}
      </>}
    </div>
  );
});

const NO_FOCUS_TO_KEEP = () => undefined;

const NOTHING_EVALUATED = "Reproducing a point needs its saved weights. No evaluation here has a checkpoint or snapshot yet.";

/** The snippet request for the latest evaluation whose saved weights a program can load; null if there is none. */
export function latestSavedEvaluation(evals: RunEvalRow[], savedSteps: number[], runId: string) {
  const row = [...evals].reverse().find((one) => savedSteps.includes(one.step));
  return row ? { run_id: runId, step: row.step } : null;
}

export const LearningRateChart = memo(function LearningRateChart({ steps, selectedMarkers }: {
  steps: RunStepRow[]; selectedMarkers?: ChartMarker[];
}) {
  const series = useMemo(() => [{ name: "Learning rate", points: steps.map((row) => ({ x: row.step, y: row.lr })), colour: 3 }], [steps]);
  return (
    <div className="run-chart">
      <h2 className="section__title">Learning rate</h2>
      <p className="run-chart__note">The unitless multiplier used when adjusting the model’s weights. A higher rate can make bigger adjustments with the same gradients and optimiser state.</p>
      <LineChart series={series} xLabel="Step" yLabel="Learning rate" selectedMarkers={selectedMarkers} height={180} formatY={formatLearningRate} />
    </div>
  );
});

export interface SpeedChartsProps {
  steps: RunStepRow[];
  /** The clipping limit, drawn on the gradient norm chart; null if the run has none. */
  gradClip: number | null;
  selectedMarkers?: ChartMarker[];
  includeSpeed?: boolean;
  configuredClip?: boolean;
}

export const UpdateSpeedChart = memo(function UpdateSpeedChart({ steps, selectedMarkers }: {
  steps: RunStepRow[]; selectedMarkers?: ChartMarker[] | undefined;
}) {
  const speed = useMemo(() => [{ name: "Tokens per second", points: steps.map((row) => ({ x: row.step, y: row.tokens_per_s })), colour: 4 }], [steps]);
  return <div className="run-chart">
    <h2 className="section__title">Speed</h2>
    <LineChart series={speed} xLabel="Step" yLabel="Tokens per second" selectedMarkers={selectedMarkers} height={180} />
    <p className="run-chart__note">Input positions divided by that update’s logged time, from preparing the batch through the weight adjustment. Evaluation and saving happen outside this interval, and so does recording gradients by layer when that setting is on.</p>
  </div>;
});

export const SpeedCharts = memo(function SpeedCharts({ steps, gradClip, selectedMarkers, includeSpeed = true, configuredClip = false }: SpeedChartsProps) {
  const norm = useMemo(() => [{ name: "Gradient norm", points: steps.map((row) => ({ x: row.step, y: row.grad_norm })), colour: 7 }], [steps]);
  const limit = gradClip !== null && gradClip > 0 ? gradClip : null;
  const references = useMemo(() => limit === null ? []
    : [{ y: limit, label: `${configuredClip ? "Configured clipping limit" : "Clipping limit"} ${formatValue(limit)}` }],
  [limit, configuredClip]);
  return (
    <div className="run-chart-pair">
      {includeSpeed && <UpdateSpeedChart steps={steps} selectedMarkers={selectedMarkers} />}
      <div className="run-chart">
        <h2 className="section__title">Gradient norm before clipping</h2>
        <LineChart series={norm} xLabel="Step" yLabel="Gradient norm" logY={!selectedMarkers} references={references} selectedMarkers={selectedMarkers} height={180} />
        <p className="run-chart__note">
          This is the combined size of the gradients before any clipping.{" "}
          {configuredClip ? (gradClip === 0 ? "The run settings switch clipping off. The older rows lack the limit used by each update."
            : "The dashed line comes from the run settings. The older rows lack the limit used by each update.")
            : limit !== null
              ? "Above the dashed limit, the lab reduces the gradients together before AdamW uses them. The weight update also depends on earlier gradients and weight decay."
              : gradClip === 0 ? "Clipping was switched off." : "See individual readings for any recorded clipping limit."}
        </p>
      </div>
    </div>
  );
});
