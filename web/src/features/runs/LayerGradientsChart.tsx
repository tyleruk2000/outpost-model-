import { useMemo } from "react";
import { Link } from "react-router";
import type { RunStepRow } from "../../api/types";
import { LineChart } from "../../components/LineChart";
import { formatCount } from "../../components/format";
import { VisualReading } from "../../components/VisualReading";

/**
 * Each layer's gradient norm at every step, drawn live beside the loss when the run
 * recorded them (Record gradients by layer). Without them, says why and where the
 * evaluation-time layer table is.
 */
export function LayerGradientsChart({ steps, runId }: { steps: RunStepRow[]; runId: string }) {
  const recorded = useMemo(() => steps.filter(row => row.layer_grad_norms), [steps]);
  const series = useMemo(() => {
    const names: string[] = [];
    for (const row of recorded) for (const name of Object.keys(row.layer_grad_norms!)) if (!names.includes(name)) names.push(name);
    return names.map((name, index) => ({
      name, colour: (index % 8) + 1, dash: index >= 8 ? "6 3" : undefined,
      points: recorded.flatMap(row => {
        const value = row.layer_grad_norms![name];
        // A zero has no place on a log axis; the readout below the chart still lists the layers.
        return value !== undefined && value > 0 ? [{ x: row.step, y: value }] : [];
      }),
    }));
  }, [recorded]);
  if (recorded.length === 0) {
    return <div className="run-chart">
      <h3 className="hardware__title">Gradients by layer</h3>
      <p className="run-chart__note">This run did not record gradients layer by layer at each step: <strong>Record gradients by layer</strong> was off
        when it started. The <a href="#layer-measurements">layer table</a> shows each parameter's gradient at every evaluation, and
        {" "}<Link to={`/runs/${runId}/one-step`}>One step</Link> replays a single update with every gradient. Turning the setting on for a new run cost about 0.4 per cent more time per step
        for Tiny and Small models on the owner's Mac (M2 Max, CPU) (<Link to="/guides/read-training-measurements#gradients-by-layer-live">how it was measured</Link>).</p>
    </div>;
  }
  const last = recorded.at(-1)!;
  const largest = Object.entries(last.layer_grad_norms!).reduce((best, entry) => entry[1] > best[1] ? entry : best);
  return <div className="run-chart">
    <h3 className="hardware__title">Gradients by layer</h3>
    <VisualReading
      what="How large each part of the model's gradient was at every training step: the embeddings, each block and the final layer norm."
      how="Across is the training step. Up is the gradient norm on a log scale: the square root of the sum of every gradient number squared in that part, as the optimiser used it after clipping. Each line is one part."
      why="The total gradient norm can hide a single layer whose gradients vanish towards zero or explode; one line per layer shows where."
      notice={`At step ${formatCount(last.step)} the largest is ${largest[0]}, ${largest[1].toPrecision(3)}. A part with more numbers sums more squares, so compare a line with itself over time rather than with a smaller part.`}
      source={<>Recorded after each update by <code>layer_gradient_norms</code> in <code>server/modellab/training/loop.py</code>, because this run started with Record gradients by layer on.</>}
      limits="A gradient's size is not how far the weights moved: AdamW rescales each step. These are after clipping, so when clipping acts they are all scaled down together."
    />
    <LineChart series={series} xLabel="Step" yLabel="Gradient norm by layer" logY height={200} />
  </div>;
}
