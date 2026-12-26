/**
 * Everything a run recorded besides its loss curve, as small multiples that open in
 * place (`components/ChartTile.tsx`): each closed tile names one measure and shows its
 * key number and its shape; opened, it is the full chart with all its explanation, the
 * teaching panel that used to sit at the foot of the page included. Nothing is removed,
 * only moved one action away, so the loss curve is not buried under a column of charts.
 */

import { useMemo } from "react";
import type { RunEvalRow, RunInfo, RunStepRow } from "../../api/types";
import { ChartTile, ChartTiles, Sparkline } from "../../components/ChartTile";
import { formatValue } from "../../components/chart";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatBytes, formatCount, formatLearningRate } from "../../components/format";
import type { ExplainTopic } from "../../content/explain";
import { trainingDeviceName } from "./hardwareHelpers";
import { Hardware } from "./Hardware";
import { LayerGradientsChart } from "./LayerGradientsChart";
import { LayerStats } from "./LayerStats";
import { LossComparison } from "./LossComparison";
import { formatLoss, isActive } from "../../api/runQueries";
import { type EvaluationSelection, LearningRateChart, SpeedCharts, UpdateSpeedChart } from "./RunCharts";
import { SampleViewer } from "./SampleViewer";
import { WhereTimeGoes } from "./WhereTimeGoes";
import { savedPartLabel } from "../../components/partNumbers";

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

/** The teaching panel for a tile, at the end of its opened body. */
function Explanation({ topic }: { topic: ExplainTopic }) {
  return <div className="explain-pair run-tile__explain"><ExplainPanel topic={topic} /></div>;
}

/** The largest part's gradient at the latest step that recorded them, for the closed tile. */
function largestLayerGradient(steps: RunStepRow[]): { step: number; name: string; value: number } | null {
  const row = [...steps].reverse().find((one) => one.layer_grad_norms);
  if (!row?.layer_grad_norms) return null;
  let best: { name: string; value: number } | null = null;
  for (const [name, value] of Object.entries(row.layer_grad_norms)) if (!best || value > best.value) best = { name, value };
  return best ? { step: row.step, ...best } : null;
}

export interface RunTilesProps {
  run: RunInfo;
  steps: RunStepRow[];
  evals: RunEvalRow[];
  vocabSize: number | null;
  vocabLoading: boolean;
  gradClip: number | null;
  selection: EvaluationSelection;
}

export function RunTiles({ run, steps, evals, vocabSize, vocabLoading, gradClip, selection }: RunTilesProps) {
  const gpt = run.kind === "gpt";
  const latest = steps.at(-1);
  const lastEval = evals.at(-1);
  const prompt = typeof run.config.sample_prompt === "string" ? run.config.sample_prompt : "";
  const rate = useMemo(() => steps.map((row) => ({ x: row.step, y: row.lr })), [steps]);
  const speed = useMemo(() => steps.map((row) => ({ x: row.step, y: row.tokens_per_s })), [steps]);
  const norm = useMemo(() => steps.map((row) => ({ x: row.step, y: row.grad_norm })), [steps]);
  const largest = largestLayerGradient(steps);
  const peakRate = steps.reduce((most, row) => Math.max(most, row.lr), 0);
  const limit = gradClip !== null && gradClip > 0 ? gradClip : null;
  const summary = run.hardware_summary;
  const recording = run.config.record_layer_gradients === true;

  return <ChartTiles label="Everything else this run recorded">
    {gpt && steps.length > 0 && <ChartTile id="loss-measures" title="What the loss measures"
      value={vocabSize ? `Uniform guess ${formatLoss(Math.log(vocabSize))} · first batch ${formatLoss(steps[0]!.loss)}` : `First batch ${formatLoss(steps[0]!.loss)}`}
      summary="The loss of a uniform guess beside this run's first losses, and the latest loss turned back into a chance.">
      <LossComparison steps={steps} evals={evals} vocabSize={vocabSize} vocabLoading={vocabLoading} />
    </ChartTile>}
    {gpt && <ChartTile id="gradients-by-layer" title="Gradients by layer"
      value={largest ? `Largest at step ${formatCount(largest.step)}: ${savedPartLabel(largest.name)}, ${formatValue(largest.value)}`
        : recording ? "None recorded yet" : "Not recorded for this run"}
      summary="How large each part's gradient was at every update, one line per part, so one part fading or exploding shows."
      explanation={<Explanation topic="gradients" />}>
      <LayerGradientsChart steps={steps} runId={run.id} recording={recording} status={run.status} />
    </ChartTile>}
    {latest && <ChartTile id="learning-rate" title="Learning rate"
      value={`${formatLearningRate(latest.lr)} at step ${formatCount(latest.step)} · peak ${formatLearningRate(peakRate)}`}
      summary="The multiplier on every weight change, step by step: its warm-up and decay."
      picture={<Sparkline name="Learning rate" points={rate} colour={3} format={formatLearningRate} />}
      explanation={<Explanation topic="learning_rate" />}>
      <LearningRateChart steps={steps} />
    </ChartTile>}
    {latest && <ChartTile id="speed" title="Speed"
      value={`${speeds.format(latest.tokens_per_s)} tokens per second at step ${formatCount(latest.step)}`}
      summary="How many tokens each update processed per second of its own time."
      picture={<Sparkline name="Tokens per second" points={speed} colour={4} format={(value) => speeds.format(value)} />}
      explanation={<Explanation topic="training_loop" />}>
      <UpdateSpeedChart steps={steps} />
    </ChartTile>}
    {latest && <ChartTile id="gradient-norm" title="Gradient norm"
      value={`${formatValue(latest.grad_norm)} at step ${formatCount(latest.step)}${limit !== null ? ` · clipping limit ${formatValue(limit)}` : ""}`}
      summary="The combined size of each update's gradients before clipping."
      picture={<Sparkline name="Gradient norm" points={norm} colour={7} />}
      explanation={<Explanation topic="gradients" />}>
      <SpeedCharts steps={steps} gradClip={gradClip} includeSpeed={false} />
    </ChartTile>}
    {<ChartTile id="samples" title="Samples"
      value={lastEval ? `Step ${formatCount(lastEval.step)} · ${formatCount(evals.length)} ${evals.length === 1 ? "sample" : "samples"}` : "No evaluation yet"}
      summary="The text the model wrote from the same prompt at each evaluation, so you can read how it changed."
      explanation={<Explanation topic="checkpoints" />}>
      <h2 className="section__title">Samples</h2>
      <SampleViewer evals={evals} prompt={prompt} />
    </ChartTile>}
    {<ChartTile id="weights-and-gradients" title="Weights and gradients" anchors={["layer-measurements"]}
      value={lastEval ? `${formatCount(lastEval.layers.length)} weight tensors at ${formatCount(evals.length)} ${evals.length === 1 ? "evaluation" : "evaluations"}` : "No evaluation yet"}
      summary="Each weight tensor's size and spread, and its gradient, at every evaluation."
      explanation={<Explanation topic="gradients" />}>
      <h2 className="section__title" id="layer-measurements" tabIndex={-1}>Weights and gradients, layer by layer</h2>
      <LayerStats evals={evals} selection={selection} />
    </ChartTile>}
    <ChartTile id="hardware" title="Hardware"
      value={summary ? `Trained on ${trainingDeviceName(summary.device)}${summary.peak_rss_bytes ? ` · peak memory ${formatBytes(summary.peak_rss_bytes)}` : ""}`
        : isActive(run) ? "Read every two seconds while it trains" : "No summary recorded"}
      summary="The processor, memory, GPU memory and disk while it trained."
      explanation={<Explanation topic="hardware" />}>
      <Hardware run={run} steps={steps} />
    </ChartTile>
    <ChartTile id="time" title="Where the time goes" anchors={["where-the-time-goes"]}
      value={run.config.measure_phases === true ? "Measured for this run" : "Not measured for this run"}
      summary="Which part of each update took the time: preparing data, predicting, finding gradients, updating, saving."
      explanation={<Explanation topic="bottlenecks" />}>
      <WhereTimeGoes run={run} />
    </ChartTile>
  </ChartTiles>;
}
