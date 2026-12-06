import { useMemo } from "react";
import { Link } from "react-router";
import type { RunStatus, RunStepRow } from "../../api/types";
import { LineChart } from "../../components/LineChart";
import { formatCount } from "../../components/format";
import { Empty, Loading } from "../../components/StateViews";
import { VisualReading } from "../../components/VisualReading";
import { savedPartLabel } from "../../components/partNumbers";

/**
 * Each layer's gradient norm at every step, drawn live beside the loss when the run
 * recorded them (Record gradients by layer). Without them, says why and where the
 * evaluation-time layer table is.
 */
export function LayerGradientsChart({ steps, runId, recording, status }: {
  steps: RunStepRow[]; runId: string;
  /** The run's `config.record_layer_gradients`: true only when the run started with the setting on. */
  recording: boolean;
  status: RunStatus;
}) {
  const recorded = useMemo(() => steps.filter(row => row.layer_grad_norms), [steps]);
  const series = useMemo(() => {
    const names: string[] = [];
    for (const row of recorded) for (const name of Object.keys(row.layer_grad_norms!)) if (!names.includes(name)) names.push(name);
    // The saved rows name blocks from 1 ("block 1" is blocks.0); the legend numbers them from 0.
    return names.map((name, index) => ({
      name: savedPartLabel(name), colour: (index % 8) + 1, dash: index >= 8 ? "6 3" : undefined,
      points: recorded.flatMap(row => {
        const value = row.layer_grad_norms![name];
        // A zero has no place on a log axis; the readout below the chart still lists the layers.
        return value !== undefined && value > 0 ? [{ x: row.step, y: value }] : [];
      }),
    }));
  }, [recorded]);
  if (recorded.length === 0 && recording) {
    return <div className="run-chart">
      <h3 className="hardware__title">Gradients by layer</h3>
      {status === "queued" || status === "running"
        ? <Loading label="Waiting for the first step's gradients by layer" />
        : <Empty title="No gradients by layer recorded"
          hint="Record gradients by layer was on for this run, but no training step has recorded them." />}
    </div>;
  }
  if (recorded.length === 0) {
    return <div className="run-chart">
      <h3 className="hardware__title">Gradients by layer</h3>
      <p className="run-chart__note">This run did not record gradients layer by layer at each step: <strong>Record gradients by layer</strong> was off
        when it started. The <a href="#layer-measurements">layer table</a> shows each parameter's gradient at every evaluation, and
        {" "}<Link to={`/runs/${runId}/one-step`}>One step</Link> replays a single update with every gradient. On the owner's Mac (M2 Max, CPU), recording them took about 2 per cent
        or less of a Tiny or Small step (<Link to="/guides/read-training-measurements#gradients-by-layer-live">how it was measured</Link>).</p>
    </div>;
  }
  const last = recorded.at(-1)!;
  const largest = Object.entries(last.layer_grad_norms!).reduce((best, entry) => entry[1] > best[1] ? entry : best);
  return <div className="run-chart">
    <h3 className="hardware__title">Gradients by layer</h3>
    <VisualReading
      what="How large each part of the model's gradient was at every training step: the embeddings (with tied weights, the default, this includes the output layer's gradient), each block, the final layer norm, and the output layer when its weights are untied."
      how="Across is the training step. Up is the gradient norm on a log scale: the square root of the sum of every gradient number squared in that part, as the optimiser used it after clipping. Each line is one part."
      why="The total gradient norm can hide a single layer whose gradients vanish towards zero or explode; one line per layer shows where."
      notice={`At step ${formatCount(last.step)} the largest is ${savedPartLabel(largest[0])}, ${largest[1].toPrecision(3)}. A part with more numbers sums more squares, so compare a line with itself over time rather than with a smaller part.`}
      source={<>Recorded after each update by <code>layer_gradient_norms</code> in <code>server/modellab/training/loop.py</code>, because this run started with Record gradients by layer on.</>}
      limits="A gradient's size is not how far the weights moved: AdamW rescales each step. These are after clipping: clipping scales every gradient by one factor, so the ratios between layers are unchanged and only the absolute sizes are capped. The run's step time and tokens per second are taken before the norms are recorded, so they leave this cost out."
    />
    <LineChart series={series} xLabel="Step" yLabel="Gradient norm by layer" logY height={200} />
  </div>;
}
