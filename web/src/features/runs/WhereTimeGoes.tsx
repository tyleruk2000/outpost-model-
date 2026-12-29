import { isEncoderRun } from "../embeddings/index.minilm";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Link, useLocation } from "react-router";
import type { RunInfo, RunPhaseRow, TrainingPhase } from "../../api/types";
import type { ChartMarker } from "../../components/LineChart";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { isActive } from "../../api/runQueries";
import { trainingDeviceName } from "./hardwareHelpers";
import { phases, totalPhases, usePhases, type PhaseTotal } from "./phaseTimings";
import "./phaseTimings.css";

const number = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1 });
/** Shared destination in a run, the comparison and the experiment's embedded comparison. */
const TIMING_ID = "where-the-time-goes";

function TimingHeading({ title }: { title: string }) {
  const heading = useRef<HTMLHeadingElement>(null);
  const location = useLocation();
  useEffect(() => {
    // A route can finish loading after the browser first tries its fragment.
    if (location.hash === `#${TIMING_ID}` || window.location.hash === `#${TIMING_ID}`) heading.current?.focus();
  }, [location.hash, location.pathname]);
  return <h2 ref={heading} tabIndex={-1} id={TIMING_ID} className="section__title">{title}</h2>;
}

const ms = (seconds: number, steps: number) => {
  const value = seconds * 1000 / steps;
  return value > 0 && value < 0.1 ? "<0.1" : number.format(value);
};
const share = (part: number, total: number) => total > 0 ? Math.round(100 * part / total) : 0;

const experiments: Record<TrainingPhase, string> = {
  data: "Keep the seed, batch size and model fixed. Compare the same token files in the lab data folder and a second location. Look at batch preparation in milliseconds per step.",
  transfer: "Try a second run with a larger batch if memory allows. Compare tokens per second as well as time per step, because the larger batch processes more text.",
  forward: "Try the same data with a narrower model. Compare prediction time per step and the loss on held-back text to see the cost of the change.",
  backward: "Try a narrower model with the same text and seed. Compare the time spent finding gradients and the loss on held-back text.",
  optimiser: "Try a narrower model with fewer weights to update. Keep the batch size and seed fixed and compare update time.",
  weight_measurement: "Repeat the run with the same settings and seed and Measure weight updates switched off. Compare time per step.",
  evaluation: "Increase the number of steps between evaluations. Compare time per step and how many points remain on the validation loss curve.",
  checkpoint: "Increase the number of steps between checkpoints. Compare saving time and count how many places remain from which training can continue.",
  snapshot: "Increase the number of steps between snapshots. Compare saving time and how many frames remain in the timeline.",
  other: "Repeat with the same settings. Compare the intervals to see whether the remaining work took a similar share each time.",
};

/**
 * The phases to show. The weight measurement's row only for a run that measures weight
 * updates and only when some interval recorded it as its own phase (lab-7va): before that,
 * its time was inside the optimiser's.
 */
function shownPhases(total: PhaseTotal, measures: boolean) {
  return phases.filter(phase => phase.key !== "weight_measurement" || (measures && total.measurement.steps > 0));
}

/** The measurement's time per step is over the steps whose intervals recorded it. */
function phaseSteps(key: TrainingPhase, total: PhaseTotal) {
  return key === "weight_measurement" ? total.measurement.steps : total.steps;
}

function phaseLabel(phase: (typeof phases)[number], total: PhaseTotal) {
  const { steps, first, last } = total.measurement;
  return phase.key === "weight_measurement" && steps < total.steps && first !== null && last !== null
    ? `${phase.label} (steps ${number.format(first)}–${number.format(last)})` : phase.label;
}

function Breakdown({ total, title, measures, explain = false }: { total: PhaseTotal; title: string; measures: boolean; explain?: boolean }) {
  // In its own sideways scroll, so at twice the text size on a phone the page never scrolls sideways.
  return <TableScroll label={title}><table className="data-table phase-table">
    <caption>{title}</caption>
    <thead><tr><th scope="col">Phase</th><th scope="col" className="data-table__num">ms/step</th><th scope="col" className="data-table__num">Share</th></tr></thead>
    <tbody>{shownPhases(total, measures).map(phase => <tr key={phase.key}>
      <th scope="row"><span className="phase-swatch" style={{backgroundColor: phase.colour}} />{phaseLabel(phase, total)}
        {explain && <span className="phase-definition">{phase.meaning}</span>}</th>
      <td className="data-table__num">{ms(total.seconds[phase.key], phaseSteps(phase.key, total))}</td>
      <td className="data-table__num">{share(total.seconds[phase.key], total.elapsed)}%</td>
    </tr>)}</tbody>
  </table></TableScroll>;
}

function PhaseChart({ rows, measures }: { rows: RunPhaseRow[]; measures: boolean }) {
  const id = useId();
  // Keep the chart legible for long runs. Combine all adjacent intervals in a bin,
  // so a slow checkpoint is still counted even when there are thousands of rows.
  const bins = useMemo(() => {
    const width = Math.ceil(rows.length / 64);
    const result = [];
    for (let i = 0; i < rows.length; i += width) {
      const group = rows.slice(i, i + width);
      result.push({ ...totalPhases(group), first: group[0]!.start_step, last: group[group.length - 1]!.step });
    }
    return result;
  }, [rows]);
  const [picked, pick] = useState<number | null>(null);
  const index = Math.min(picked ?? bins.length - 1, bins.length - 1);
  const current = bins[index]!;
  const biggest = Math.max(...phases.map(phase => current.seconds[phase.key]));
  const biggestNames = phases.filter(phase => current.seconds[phase.key] === biggest).map(phase => phase.label.toLowerCase()).join(", ");
  const peak = Math.max(...bins.map(bin => bin.elapsed / bin.steps));
  const width = 640 / bins.length;
  const steps = current.first === current.last ? `Step ${current.first}` : `Steps ${current.first}–${current.last}`;
  return <div className="phase-chart">
    <figure>
      <figcaption>Average time per training step</figcaption>
      <div className="phase-axis">Top of scale · {ms(peak, 1)} ms/step</div>
      <svg role="img" aria-label="Time per training step by phase" viewBox="0 0 640 120" preserveAspectRatio="none">
        <line x1="0" x2="640" y1="60" y2="60" stroke="var(--chart-grid)" />
        {bins.map((bin, i) => {
          let y = 120;
          return <g key={bin.first} onClick={() => pick(i)}>{phases.map(phase => {
            const height = peak ? 120 * bin.seconds[phase.key] / bin.steps / peak : 0;
            y -= height;
            return <rect key={phase.key} x={i * width} y={y} width={width * .94} height={height} fill={phase.colour} />;
          })}
          <rect x={i * width} y={0} width={width} height={120} fill="transparent" />
          {index === i && <rect x={i * width + 1} y={1} width={width * .94 - 2} height={118} fill="none" stroke="var(--ink-1)" strokeDasharray="3 3" />}
          </g>;
        })}
      </svg>
      <div className="phase-axis phase-axis--ends"><span>Step {bins[0]!.first}</span><span>Step {bins[bins.length - 1]!.last}</span></div>
    </figure>
    <p>Read the bars from left to right. Each covers consecutive steps. The height adds up their average time in milliseconds. Each band has a matching row below.</p>
    <Explained id="runs.phases.group">
      {control => <>
        <label htmlFor={id}>Inspect a group of steps</label> <strong>{steps}</strong>
        <input {...control} id={id} type="range" min="0" max={bins.length - 1} value={index} disabled={bins.length < 2}
      aria-valuetext={steps} onChange={event => pick(Number(event.target.value))} />
      </>}
    </Explained>
    <Breakdown total={current} title={`${steps} · phase breakdown`} measures={measures} explain />
    <p>In {steps.toLowerCase()}, {biggestNames} {phases.filter(phase => current.seconds[phase.key] === biggest).length > 1 ? "tie for the largest recorded component" : "is the largest recorded component"}, at {ms(biggest, current.steps)} ms per step. This describes this group, not necessarily the whole run.</p>
  </div>;
}

function MeasuredPhases({ rows, compact, completed, measures }: {
  rows: RunPhaseRow[]; compact: boolean; completed: number | null; measures: boolean;
}) {
  const total = useMemo(() => totalPhases(rows), [rows]);
  const largest = phases.reduce((a, b) => total.seconds[b.key] > total.seconds[a.key] ? b : a);
  const modes = new Set(rows.map(r => r.read_mode));
  const locations = [...new Set(rows.map(r => r.location_name))].join(", ");
  const devices = [...new Set(rows.map(row => row.device))].map(trainingDeviceName);
  const lastTimedStep = rows[rows.length - 1]!.step;
  const intervals = `${number.format(rows.length)} recorded ${rows.length === 1 ? "interval" : "intervals"}`;
  const model = total.seconds.forward + total.seconds.backward + total.seconds.optimiser;
  return <div className="phase-readout">
    <p className="phase-average">{ms(total.elapsed, total.steps)} ms per step across {number.format(total.steps)} measured {total.steps === 1 ? "step" : "steps"}.</p>
    {completed === null
      ? <p>The latest timed step is {number.format(lastTimedStep)}. These averages use {intervals}.</p>
      : <p>Timings cover {number.format(total.steps)} of {number.format(completed)} completed steps in {intervals}.</p>}
    <p>Recorded training {devices.length === 1 ? "device" : "devices"} · {devices.join(", ")}.</p>
    <p><strong>{share(total.seconds[largest.key], total.elapsed)}% of measured time went to {largest.label.toLowerCase()}.</strong>{" "}
      Making predictions, finding gradients and updating weights together took {share(model, total.elapsed)}%.</p>
    <p>Token location · <strong>{locations}</strong>. {modes.has("mapped") && "The training split was memory-mapped. Windows can come from the file or from pages the computer kept in memory. "}
      {modes.has("memory") && "The training split fitted in memory. Reading its file at start-up is outside this chart. Preparing later batches reads the copy in memory. "}</p>
    {compact ? <Breakdown total={total} title="All measured steps" measures={measures} /> : <>
      <p>Preparing the update batches requested {number.format(total.bytes)} bytes of token windows. Evaluation reads are timed separately under Evaluating progress and are excluded from this byte count.
        {total.seconds.data > 0 && <> That gives {number.format(total.bytes / 1e6 / total.seconds.data)} MB/s across batch preparation.</>} Inputs and targets overlap and both count.
        This rate includes choosing and assembling the batch. Physical disk and network traffic were not measured.</p>
      <PhaseChart rows={rows} measures={measures} />
      <p><strong>Try one change.</strong> {experiments[largest.key]}</p>
      <p>Evaluation and saves count here across all the steps in their group. The existing tokens-per-second chart measures only the training update. Pauses and start-up are outside both charts.
        {rows.some(row => row.device !== "cpu") && " Timing waited for the GPU at each mark. These waits can make a timed run slower."}</p>
    </>}
  </div>;
}

/** Intervals written before the measurement had its own phase hold it inside the optimiser's. */
function MeasurementNote({ rows, measures }: { rows: RunPhaseRow[]; measures: boolean }) {
  if (!measures) return null;
  const first = rows.find(row => row.seconds.weight_measurement !== undefined);
  if (!first) return <p>The optimiser phase includes the optional weight measurement.</p>;
  const earlier = rows.filter(row => row.seconds.weight_measurement === undefined && row.step < first.start_step);
  return earlier.length > 0
    ? <p>Up to step {number.format(earlier[earlier.length - 1]!.step)}, the optimiser phase includes the optional weight measurement.</p>
    : null;
}

function PhaseData({ run, compact, selectedMarkers }: { run: RunInfo; compact: boolean; selectedMarkers?: ChartMarker[] | undefined }) {
  const query = usePhases(run.id);
  if (query.isPending) return <Loading label="Loading the phase timings" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  // A live run can be several updates ahead of its latest published timing interval.
  const completed = isActive(run) ? null : run.step;
  if (query.data.length === 0) {
    const coverage = completed === null ? "" : `0 of ${number.format(completed)} completed steps have a recorded timing. `;
    return <Empty title="No completed timing interval" hint={coverage + "The lab writes an interval after up to ten steps, at a checkpoint or when a run stops after an update."} />;
  }
  const rows = query.data;
  const measures = run.config.measure_weight_updates === true;
  return <>
    {selectedMarkers?.map(marker => {
      const interval = rows.find(row => row.start_step <= marker.x && row.step >= marker.x);
      return <p key={marker.x}>{marker.label} {number.format(marker.x)}. {interval
        ? `A recorded timing interval covers steps ${number.format(interval.start_step)}–${number.format(interval.step)}. Its durations describe the whole interval.`
        : "No recorded training phase interval covers this step."}</p>;
    })}
    <MeasurementNote rows={rows} measures={measures} />
    <MeasuredPhases rows={rows} compact={compact} completed={completed} measures={measures} />
  </>;
}

export function WhereTimeGoes({ run, compact = false, selectedMarkers }: {
  run: RunInfo; compact?: boolean; selectedMarkers?: ChartMarker[];
}) {
  return <>
    {!compact && <TimingHeading title="Where the time goes" />}
    {isEncoderRun(run) ? <Empty title="No phase breakdown for this encoder"
      hint="Hardware shows the processor, memory and speed readings the lab recorded." />
      : run.config.measure_phases === true ? <PhaseData run={run} compact={compact} selectedMarkers={selectedMarkers} />
      : <Empty title="Phase timing was off or unavailable for this run" hint="For a new GPT run, select Measure training phases under Where it runs on Train." />}
  </>;
}

export function ComparePhases({ runs }: { runs: RunInfo[] }) {
  return <section className="compare-section" aria-label="Time per training step"><TimingHeading title="Time per training step" /><p>Read across the runs. One millisecond (ms) is a thousandth of a second. Compare milliseconds per step for the same phase. A percentage can rise simply because another phase got faster.</p>
    <div className="compare-phases">{runs.map(run => <section key={run.id} aria-label={`Phase timings for ${run.id}`}>
      <h3><Link to={`/runs/${run.id}#${TIMING_ID}`}>Run {run.id}</Link></h3><WhereTimeGoes run={run} compact /></section>)}</div></section>;
}
