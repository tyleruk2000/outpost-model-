/**
 * The run's step-by-step charts: the loss (with the baseline of a uniform guess), the
 * learning rate, and the speed and gradient norm. Each is memoised on the rows it
 * draws, so evaluations arriving do not redraw the step charts and the other way round.
 */

import { memo, useMemo, useState } from "react";
import type { RunEvalRow, RunStepRow } from "../../api/types";
import { formatValue } from "../../components/chart";
import { formatCount } from "../../components/format";
import { LineChart } from "../../components/LineChart";
import { ReproduceThis } from "../../components/ReproduceThis";
import { formatLoss } from "./queries";

export interface LossChartProps {
  steps: RunStepRow[];
  evals: RunEvalRow[];
  checkpoints: number[];
  /** The tokeniser's vocabulary size, for the baseline; null until it is known. */
  vocabSize: number | null;
  /** The run, for "Reproduce this in Python": given only for a model whose evaluations a snippet can repeat. */
  reproduceRunId?: string;
  savedSteps?: number[];
}

/**
 * What the latest evaluation suggests: overfitting once the validation loss has
 * risen clearly from its lowest point, a widening gap before that.
 */
export function lossVerdict(evals: RunEvalRow[]): string {
  const last = evals[evals.length - 1];
  if (!last) return "";
  const where = `At step ${formatCount(last.step)} the validation loss is ${formatLoss(last.val_loss)} and the training loss ${formatLoss(last.train_loss)}`;
  const best = evals.reduce((low, row) => (row.val_loss < low.val_loss ? row : low), last);
  if (last.val_loss - best.val_loss > 0.1) {
    return `${where}. The validation loss was lowest, ${formatLoss(best.val_loss)}, at step ${formatCount(best.step)} and has risen since. This may indicate overfitting: fitting the training text more closely without improving on this held-back text. The lowest measured validation loss is not proof of useful answers or performance on other text.`;
  }
  if (last.val_loss - last.train_loss > 0.15) {
    return `${where}: the model does noticeably better on text it trains on, a sign it may be starting to learn that text by heart.`;
  }
  return `${where}: close together on these samples. This alone does not establish that the model will work well on other text or answer questions correctly.`;
}

export const LossChart = memo(function LossChart({ steps, evals, checkpoints, vocabSize, reproduceRunId, savedSteps = checkpoints }: LossChartProps) {
  const [logY, setLogY] = useState(false);
  const [selection, setSelection] = useState<{ run?: string; step: number } | null>(null);
  const selected = selection?.run === reproduceRunId ? selection?.step : undefined;
  const latest = reproduceRunId ? latestSavedEvaluation(evals, savedSteps, reproduceRunId) : null;
  const step = selected ?? latest?.step;
  const hasEvaluation = step !== undefined && evals.some((row) => row.step === step);
  const request = reproduceRunId && step !== undefined && hasEvaluation && savedSteps.includes(step) ? { run_id: reproduceRunId, step } : null;
  const reason = step === undefined ? NOTHING_EVALUATED : hasEvaluation
    ? `Step ${formatCount(step)} has a recorded evaluation, but its weights are unavailable.`
    : `Step ${formatCount(step)} has no recorded evaluation.`;
  const series = useMemo(
    () => [
      { name: "Training loss (each step)", points: steps.map((row) => ({ x: row.step, y: row.loss })), colour: 1, faint: true },
      { name: "Training loss", points: evals.map((row) => ({ x: row.step, y: row.train_loss })), colour: 1, dots: true },
      { name: "Validation loss", points: evals.map((row) => ({ x: row.step, y: row.val_loss })), colour: 2, dots: true },
    ],
    [steps, evals],
  );
  const markers = useMemo(() => checkpoints.map((step) => ({ x: step, label: "Checkpoint" })), [checkpoints]);
  const baseline = vocabSize ? Math.log(vocabSize) : null;
  const references = useMemo(() => (baseline === null ? [] : [{ y: baseline, label: `ln ${vocabSize} = ${baseline.toFixed(2)}` }]), [baseline, vocabSize]);
  const verdict = lossVerdict(evals);

  return (
    <div className="run-chart">
      <div className="run-chart__header">
        <h2 className="section__title">Loss</h2>
        <label className="run-chart__toggle">
          <input type="checkbox" checked={logY} onChange={(event) => setLogY(event.target.checked)} />
          Log scale
        </label>
      </div>
      <dl className="run-chart__reading-key" aria-label="How to read loss">
        <div><dt>Across → training steps</dt><dd>One step updates the model’s numbers once.</dd></div>
        <div><dt>Lower ↓ smaller prediction penalty</dt><dd>Loss measures the penalty for next-token guesses. It is not a percentage correct.</dd></div>
        <div><dt>Compare the two sets of text</dt><dd>Training: practice text. Validation: text held back from updates.</dd></div>
      </dl>
      <LineChart series={series} xLabel="Step" yLabel="Loss" logY={logY} markers={markers} references={references} height={260}
        onReadX={reproduceRunId ? (value) => setSelection({ run: reproduceRunId, step: value }) : undefined} />
      <details className="run-chart__detail"><summary>Chart markers and scale</summary><p className="run-chart__note">
        {baseline !== null ? (
          <>
            The dashed line is <code>ln {vocabSize}</code> = {baseline.toFixed(2)}: the loss of a model that gives each of the {vocabSize} tokens the same
            chance. An untrained model is usually near it. Below it means better next-token predictions than uniform guessing on the measured text.{" "}
          </>
        ) : null}
        {checkpoints.length > 0 ? "Dotted lines mark checkpoints: saved model weights and training state. " : null}
        Log scale spaces values by ratios instead of equal differences; it does not change the measurements.
      </p></details>
      {verdict ? <p className="run-chart__note">{verdict}</p> : null}
      {reproduceRunId ? <>
        <p className="run-chart__note" aria-live="polite">{request ? `Python uses the recorded evaluation at step ${formatCount(request.step)}. Click a chart point or use the arrow keys on the chart to select another step.` : reason}</p>
        <ReproduceThis name="loss_curve" request={request} emptyReason={reason} />
      </> : null}
    </div>
  );
});

const NOTHING_EVALUATED = "Reproducing a point needs its saved weights. No evaluation here has a checkpoint or snapshot yet.";

/** The snippet request for the latest evaluation whose saved weights a program can load; null if there is none. */
export function latestSavedEvaluation(evals: RunEvalRow[], savedSteps: number[], runId: string) {
  const row = [...evals].reverse().find((one) => savedSteps.includes(one.step));
  return row ? { run_id: runId, step: row.step } : null;
}

export const LearningRateChart = memo(function LearningRateChart({ steps }: { steps: RunStepRow[] }) {
  const series = useMemo(() => [{ name: "Learning rate", points: steps.map((row) => ({ x: row.step, y: row.lr })), colour: 3 }], [steps]);
  return (
    <div className="run-chart">
      <h2 className="section__title">Learning rate</h2>
      <p className="run-chart__note">The multiplier used when adjusting the model’s weights. This line follows the chosen schedule; it is not an accuracy score.</p>
      <LineChart series={series} xLabel="Step" yLabel="Learning rate" height={180} />
    </div>
  );
});

export interface SpeedChartsProps {
  steps: RunStepRow[];
  /** The clipping limit, drawn on the gradient norm chart; null if the run has none. */
  gradClip: number | null;
}

export const SpeedCharts = memo(function SpeedCharts({ steps, gradClip }: SpeedChartsProps) {
  const speed = useMemo(() => [{ name: "Tokens per second", points: steps.map((row) => ({ x: row.step, y: row.tokens_per_s })), colour: 4 }], [steps]);
  const norm = useMemo(() => [{ name: "Gradient norm", points: steps.map((row) => ({ x: row.step, y: row.grad_norm })), colour: 7 }], [steps]);
  const limit = gradClip !== null && gradClip > 0 ? gradClip : null;
  const references = useMemo(() => (limit === null ? [] : [{ y: limit, label: `Clipping limit ${formatValue(limit)}` }]), [limit]);
  return (
    <div className="run-chart-pair">
      <div className="run-chart">
        <h2 className="section__title">Speed</h2>
        <LineChart series={speed} xLabel="Step" yLabel="Tokens per second" height={180} />
        <p className="run-chart__note">Tokens learnt from per second of each step: batch size × context length ÷ the step's time, not counting evaluations.</p>
      </div>
      <div className="run-chart">
        <h2 className="section__title">Gradient norm before clipping</h2>
        <LineChart series={norm} xLabel="Step" yLabel="Gradient norm" logY references={references} height={180} />
        <p className="run-chart__note">
          This is the combined size of the gradients before any clipping.{" "}
          {limit !== null
            ? "Above the dashed limit, the lab reduces the gradients together before AdamW uses them. The weight update also depends on earlier gradients and weight decay."
            : gradClip === 0 ? "Clipping was switched off." : "There is no recorded clipping limit for this run."}
        </p>
      </div>
    </div>
  );
});
