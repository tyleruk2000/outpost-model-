import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useId } from "react";
import { LineChart } from "../../components/LineChart";
import { formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { VisualReading } from "../../components/VisualReading";
import { schedulePreviewQuery, type SchedulePreview } from "./queries";

const rate = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3 });
const lr = (value: number) => value !== 0 && Math.abs(value) < 1e-3 ? value.toExponential(2) : rate.format(value);

/** What is worth noticing in this schedule, read from the points the server returned. */
export function scheduleNotes(preview: SchedulePreview, learningRate: number, warmupSteps: number, steps: number): string[] {
  const points = preview.points;
  const first = points[0];
  const last = points.at(-1);
  if (!first || !last) return [];
  const highest = points.reduce((best, point) => point.lr > best.lr ? point : best, first);
  const notes = [`Step 1 uses ${lr(first.lr)}; the last step, ${formatCount(last.step)}, uses ${lr(last.lr)}.`];
  if (steps === 1) {
    notes.push(warmupSteps > 1
      ? `With one step and ${formatCount(warmupSteps)} warm-up steps, that single update uses ${lr(first.lr)}, 1/${formatCount(warmupSteps)} of the learning rate.`
      : warmupSteps === 1
        ? `With one step and one warm-up step, warm-up ends at that step, so it uses the full rate, ${lr(first.lr)}.`
        : `With one step and no warm-up, the decay runs over that single step, so it uses ${lr(first.lr)}, a tenth of the learning rate.`);
  } else if (warmupSteps === 0) {
    notes.push("No warm-up: decay starts at once, so step 1 is already just below the full rate.");
  } else if (warmupSteps === steps) {
    notes.push(`Warm-up ends at the last step, so the rate reaches ${lr(learningRate)} only there and never decays.`);
  } else if (warmupSteps > steps) {
    notes.push(`Warm-up is longer than the run, so the rate never reaches ${lr(learningRate)}: the highest is ${lr(highest.lr)} at the last step.`);
  } else {
    notes.push(`The rate climbs in a straight line to its peak of ${lr(highest.lr)} at step ${formatCount(highest.step)}, the end of warm-up, then falls along half a cosine to ${lr(learningRate * preview.final_fraction)}, a tenth of it, at the last step.`);
  }
  return notes;
}

/**
 * The learning-rate schedule a run with the form's current settings would follow,
 * before Start. The server computes every point with `lr_at`, the function the training
 * loop calls (`server/modellab/training/schedule.py`), so the preview cannot drift from the run.
 */
export function SchedulePreviewChart({ learningRate, warmupSteps, steps, problems = [] }: {
  learningRate: number | null; warmupSteps: number | null; steps: number | null;
  /** The form's own messages for these three settings; any one means no schedule is drawn. */
  problems?: string[];
}) {
  const heading = useId();
  const ready = learningRate !== null && warmupSteps !== null && steps !== null && problems.length === 0;
  const query = useQuery({ ...schedulePreviewQuery(learningRate ?? 0, warmupSteps ?? 0, steps ?? 0), enabled: ready, placeholderData: keepPreviousData });
  let body;
  if (!ready) {
    body = <Empty title="No schedule to draw yet" hint={problems.length > 0
      ? problems.join(" ")
      : "Correct the learning rate, warm-up steps and training steps to draw the schedule they give."} />;
  } else if (query.isError) {
    body = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  } else if (!query.data) {
    body = <Loading label="Calculating the schedule" />;
  } else {
    const notes = scheduleNotes(query.data, learningRate, warmupSteps, steps);
    const points = query.data.points.map(point => ({ x: point.step, y: point.lr }));
    const markers = warmupSteps > 0 && warmupSteps < steps ? [{ x: warmupSteps, label: "End of warm-up" }] : [];
    body = <>
      <VisualReading
        what="The learning rate the optimiser will use at each training step of this run, calculated from the settings above."
        how="Across is the training step, from 1 to the last. Up is the learning rate: it sets the size of the step AdamW takes for every weight at that step. The dashed lines mark the rate you set and a tenth of it."
        why="A fixed rate is not used: small steps first, while the weights are random and the gradients large and inconsistent; then a slow fall, so the last updates let the weights settle instead of bouncing around a low point."
        notice={notes.join(" ")}
        source={<>Calculated by the lab server with <code>lr_at</code> in <code>server/modellab/training/schedule.py</code>, the same function the training loop calls at every step.{query.data.sampled ? " A run this long is drawn from 1,000 evenly spaced steps plus the end of warm-up, the step after it and the last step." : " Every step is calculated; the chart thins very long lines for drawing only, and the keyboard readout uses every point."}</>}
        limits="This is calculated, not measured: no run has used it yet. It says nothing about whether this rate suits this model and data; the loss chart of a run shows that."
      />
      {points.length > 1
        ? <LineChart series={[{ name: "Learning rate", points }]} xLabel="Training step" yLabel="Learning rate"
          formatY={lr} markers={markers} labelMarkers referenceLabelsAside
          references={[{ y: learningRate, label: "Rate set" }, { y: learningRate * query.data.final_fraction, label: "A tenth" }]} />
        : <p>One step: the run makes a single update at a learning rate of {lr(query.data.points[0]?.lr ?? 0)}.</p>}
      {query.isFetching && <p role="status">Updating the schedule…</p>}
    </>;
  }
  return <section className="train__schedule" aria-labelledby={heading}>
    <h3 id={heading}>Learning-rate schedule, calculated from these settings</h3>
    {body}
  </section>;
}
