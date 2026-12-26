/**
 * What the machine was doing while the run trained (`/runs/<id>`, the Hardware
 * section): the summary figures, then charts on the same step axis as the loss —
 * speed, processor use, memory against the machine's total, GPU memory against the
 * card's (where there is a GPU), how busy the GPU was (NVIDIA only), the run folder's
 * size and the free disk. Live from `run.hardware` events, one every two seconds.
 *
 * Each chart's legend says its latest values in words, its text alternative; the
 * figures above say the rest.
 */

import { isEncoderRun } from "../embeddings/index.minilm";
import { memo, useMemo } from "react";
import type { HardwareSummary, RunHardwareRow, RunInfo, RunStepRow } from "../../api/types";
import type { Point } from "../../components/chart";
import { byteUnit, formatBytes, formatCount } from "../../components/format";
import { LineChart, type ChartMarker } from "../../components/LineChart";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { roughDuration } from "../train/index.estimates";
import { summariseSoFar, trainingDeviceName, useRunHardware } from "./hardwareHelpers";
import { isActive } from "../../api/runQueries";

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
// Free disk changes by megabytes against tens of gigabytes: its axis needs the decimals.
const fineSizes = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 3 });
const formatFine = (value: number) => fineSizes.format(value);
const percents = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

const CUDA_NO_USE = "GPU utilisation is unavailable for these readings.";

/**
 * What 100% means on this machine, and why a run that keeps PyTorch fully busy can
 * sit well below it: PyTorch computes with as many threads as the lab gives it (half
 * the hardware threads, unless `MODELLAB_THREADS` says otherwise).
 */
export function processorNote(logical: number | null, physical: number | null, torchThreads: number | null): string {
  const machine =
    logical !== null
      ? `100% is all ${formatCount(logical)} of this machine's hardware threads busy all the time${
          physical !== null && physical !== logical ? ` (${formatCount(physical)} cores, each running ${formatCount(Math.round(logical / physical))} threads)` : ""
        }.`
      : "100% is every one of the machine's hardware threads busy all the time.";
  if (torchThreads === null || logical === null) return machine;
  const ceiling = Math.min(100, (torchThreads / logical) * 100);
  const threads = torchThreads === 1 ? "1 thread, so a run that keeps it busy" : `${formatCount(torchThreads)} threads, so a run that keeps them all busy`;
  return `${machine} PyTorch computes with ${threads} shows about ${formatCount(Math.round(ceiling))}%.`;
}

/** One point per reading that has the figure `read` picks, in `divisor`s of it. */
function points(rows: RunHardwareRow[], read: (row: RunHardwareRow) => number | null | undefined, divisor = 1): Point[] {
  const found: Point[] = [];
  for (const row of rows) {
    const value = read(row);
    if (value !== null && value !== undefined && Number.isFinite(value)) found.push({ x: row.step, y: value / divisor });
  }
  return found;
}

/** The largest value `read` gives over `rows`, or 0. */
function largest(rows: RunHardwareRow[], read: (row: RunHardwareRow) => number | null | undefined): number {
  let most = 0;
  for (const row of rows) most = Math.max(most, read(row) ?? 0);
  return most;
}

function lastOf<T>(rows: RunHardwareRow[], read: (row: RunHardwareRow) => T | null | undefined): T | null {
  for (let index = rows.length - 1; index >= 0; index--) {
    const value = read(rows[index] as RunHardwareRow);
    if (value !== null && value !== undefined) return value;
  }
  return null;
}

/** How long the run took, as the hardware summary recorded it, pauses included. */
export function sessionTime(summary: HardwareSummary): string {
  const seconds = summary.duration_s;
  if (!summary.duration_incomplete) return roughDuration(seconds);
  if (seconds <= 0) return "Time unavailable";
  const subsecond = seconds < 1;
  const value = Math.floor(subsecond ? seconds * 1000 : seconds);
  if (value === 0) return "Under 1 millisecond recorded";
  const unit = subsecond ? "millisecond" : "second";
  return `At least ${formatCount(value)} ${unit}${value === 1 ? "" : "s"} recorded`;
}

function Figures({ summary, live, rows, encoder }: { summary: HardwareSummary; live: boolean; rows: RunHardwareRow[]; encoder: boolean }) {
  const peak = (what: string) => (live ? `${what[0]?.toUpperCase()}${what.slice(1)}, peak so far` : `Peak ${what}`);
  const threads = lastOf(rows, (row) => row.threads);
  const torchThreads = lastOf(rows, (row) => row.torch_threads);
  const temperature = lastOf(rows, (row) => row.gpu?.temperature_c);
  return (
    <dl className="hardware-figures">
      <div>
        <dt>Device</dt>
        <dd>{trainingDeviceName(summary.device)}</dd>
      </div>
      <div>
        <dt>{live ? "Session time so far" : "Session time"}</dt>
        <dd className="num">{sessionTime(summary)}</dd>
      </div>
      {!encoder && <div>
        <dt>Mean speed</dt>
        <dd className="num">{summary.mean_tokens_per_s !== null ? `${speeds.format(summary.mean_tokens_per_s)} tokens/s` : "no steps yet"}</dd>
      </div>}
      <div>
        <dt>{peak("process memory")}</dt>
        <dd className="num">{summary.peak_rss_bytes !== null ? formatBytes(summary.peak_rss_bytes) : "not read"}</dd>
      </div>
      <div>
        <dt>{peak("GPU memory")}</dt>
        <dd className="num">{summary.peak_gpu_bytes !== null ? formatBytes(summary.peak_gpu_bytes) : summary.device === "cpu" ? "no GPU used" : "not read"}</dd>
      </div>
      {torchThreads !== null ? (
        <div>
          <dt>PyTorch compute threads</dt>
          <dd className="num">{formatCount(torchThreads)}</dd>
        </div>
      ) : null}
      {threads !== null ? (
        <div>
          <dt>Process threads, all told</dt>
          <dd className="num">{formatCount(threads)}</dd>
        </div>
      ) : null}
      {temperature !== null ? (
        <div>
          <dt>GPU temperature</dt>
          <dd className="num">{percents.format(temperature)} °C</dd>
        </div>
      ) : null}
    </dl>
  );
}

export interface HardwareChartsProps {
  externalWeights: string | null;
  rows: RunHardwareRow[];
  steps: RunStepRow[];
  encoder?: boolean;
  selectedMarkers?: ChartMarker[] | undefined;
  recordedDevice?: string;
  includeSpeed?: boolean;
  /** Whether the run is still training: a finished run's empty processor chart says why. */
  live?: boolean;
}

/** A finished run's processor chart with no figure: why there is none. */
const NO_PROCESSOR_FIGURE = "No processor use was recorded for this run. It is measured since the sample before, and the lab records none over less than a tenth of a second, so a very short run can have none.";

/** The charts alone, from the readings and steps given. */
export const HardwareCharts = memo(function HardwareCharts({ rows, steps, externalWeights, encoder = false,
  selectedMarkers, recordedDevice = "unknown", includeSpeed = true, live = true }: HardwareChartsProps) {
  const speed = useMemo(() => [{ name: "Tokens per second", points: steps.map((row) => ({ x: row.step, y: row.tokens_per_s })), colour: 4 }], [steps]);
  const processor = useMemo(() => [{ name: "Processor use", points: points(rows, (row) => row.cpu_percent), colour: 5 }], [rows]);

  const memoryTotal = lastOf(rows, (row) => row.system_total_bytes);
  const memoryUnit = byteUnit(Math.max(memoryTotal ?? 0, largest(rows, (row) => row.rss_bytes)));
  const memory = useMemo(
    () => [
      { name: "This process", points: points(rows, (row) => row.rss_bytes, memoryUnit.divisor), colour: 1 },
      {
        name: "Whole machine in use",
        points: points(
          rows,
          (row) => (row.system_total_bytes !== null && row.system_free_bytes !== null ? row.system_total_bytes - row.system_free_bytes : null),
          memoryUnit.divisor,
        ),
        colour: 2,
        faint: true,
      },
    ],
    [rows, memoryUnit.divisor],
  );
  const memoryReferences = useMemo(
    () => (memoryTotal !== null ? [{ y: memoryTotal / memoryUnit.divisor, label: `the machine's memory, ${formatBytes(memoryTotal)}` }] : []),
    [memoryTotal, memoryUnit.divisor],
  );

  const gpuKind = lastOf(rows, (row) => row.gpu?.kind);
  const gpuNote = lastOf(rows, row => row.gpu?.kind === gpuKind ? row.gpu?.note : undefined);
  const gpuTotal = lastOf(rows, (row) => row.gpu?.total_bytes);
  const gpuUnit = byteUnit(Math.max(gpuTotal ?? 0, largest(rows, (row) => row.gpu?.reserved_bytes ?? row.gpu?.allocated_bytes)));
  const gpuMemory = useMemo(
    () => [
      { name: "Held by tensors", points: points(rows, (row) => row.gpu?.allocated_bytes, gpuUnit.divisor), colour: 3 },
      { name: gpuKind === "mps" ? "Held by Metal for the lab" : "Reserved by PyTorch",
        points: points(rows, (row) => row.gpu?.reserved_bytes, gpuUnit.divisor), colour: 3, faint: true },
    ],
    [rows, gpuKind, gpuUnit.divisor],
  );
  const gpuReferences = useMemo(() => {
    if (gpuTotal === null) return [];
    const label = gpuKind === "mps" ? `Metal's recommended most, ${formatBytes(gpuTotal)}` : `the card's memory, ${formatBytes(gpuTotal)}`;
    return [{ y: gpuTotal / gpuUnit.divisor, label }];
  }, [gpuTotal, gpuKind, gpuUnit.divisor]);
  const gpuUse = useMemo(() => [{ name: "Whole GPU busy", points: points(rows, (row) => row.gpu?.utilisation), colour: 6 }], [rows]);
  const hasGpuUse = (gpuUse[0]?.points.length ?? 0) > 0;

  const folderUnit = byteUnit(largest(rows, (row) => row.run_bytes));
  const folderLabel = externalWeights ? "Run files" : "Run folder";
  const folder = useMemo(() => [{ name: folderLabel, points: points(rows, (row) => row.run_bytes, folderUnit.divisor), colour: 7, dots: true }], [rows, folderUnit.divisor, folderLabel]);
  const diskUnit = byteUnit(largest(rows, (row) => row.disk_free_bytes));
  const disk = useMemo(() => [{ name: "Free disk", points: points(rows, (row) => row.disk_free_bytes, diskUnit.divisor), colour: 8 }], [rows, diskUnit.divisor]);
  const torchThreads = lastOf(rows, (row) => row.torch_threads);
  const logical = lastOf(rows, (row) => row.logical_cores);
  const physical = lastOf(rows, (row) => row.physical_cores);

  return (
    <>
      <div className="run-chart-pair">
        {includeSpeed && <div className="run-chart">
          <h3 className="hardware__title">Speed</h3>
          <LineChart series={speed} xLabel="Step" yLabel="Tokens per second" selectedMarkers={selectedMarkers} height={170} />
        </div>}
        <div className="run-chart">
          <h3 className="hardware__title">Processor</h3>
          <p className="run-chart__note">These samples help you check where computation is happening. The horizontal axis is the last training step reported when sampled, not elapsed time. A line joins recorded samples; it does not measure everything between them. A run shorter than two seconds has two samples: its start and its end. Processor use is measured since the sample before, so the first sample normally has none. Process readings cover the lab’s other work too. The selected-step tables below distinguish an exact sample from nearby readings.</p>
          <LineChart series={processor} xLabel="Step" yLabel="Processor use (% of the whole machine)" selectedMarkers={selectedMarkers} height={170}
            emptyText={live ? undefined : NO_PROCESSOR_FIGURE} />
          <p className="run-chart__note">
            {processorNote(logical, physical, torchThreads)}
          </p>
        </div>
      </div>
      <div className="run-chart-pair">
        <div className="run-chart">
          <h3 className="hardware__title">Memory</h3>
          <LineChart series={memory} xLabel="Step" yLabel={`Memory (${memoryUnit.unit})`} references={memoryReferences}
            selectedMarkers={selectedMarkers} height={170} />
          <p className="run-chart__note">{memoryTotal !== null && "The dashed line is all the machine's memory. "}
            The lab process holds PyTorch, model arrays and other work it is doing. Other processes use memory too.</p>
        </div>
        {gpuKind !== null ? (
          <div className="run-chart">
            <h3 className="hardware__title">GPU memory</h3>
            <LineChart series={gpuMemory} xLabel="Step" yLabel={`GPU memory (${gpuUnit.unit})`} references={gpuReferences}
              selectedMarkers={selectedMarkers} height={170} />
            <p className="run-chart__note">
              {gpuKind === "mps"
                ? "On a Mac the GPU shares the machine's memory. Memory held by Metal can include the tensors, so reading these counters separately avoids double-counting."
                : "PyTorch's reserved memory includes the allocations its tensors are using."}
              {gpuTotal !== null && (gpuKind === "mps" ? " The dashed line is Metal's recommended limit." : " The dashed line is all the card's memory.")}
            </p>
            {gpuTotal === null && <p className="run-chart__note">GPU memory capacity was unavailable.</p>}
            {!gpuMemory.some(series => series.points.length) && <p className="run-chart__note">GPU memory readings are unavailable.</p>}
          </div>
        ) : (
          <div className="run-chart">
            <h3 className="hardware__title">GPU memory</h3>
            <p className="run-chart__note">{recordedDevice === "cpu" ? "This run used the CPU for training." : "GPU memory readings are unavailable for this run."}</p>
          </div>
        )}
      </div>
      {gpuKind !== null ? (
        <div className="run-chart">
          <h3 className="hardware__title">How busy the GPU was</h3>
          {hasGpuUse ? (
            <>
              <LineChart series={gpuUse} xLabel="Step" yLabel="Whole GPU busy (%)" selectedMarkers={selectedMarkers} height={150} />
              <p className="run-chart__note">This percentage measures the whole GPU, including work from other programs.</p>
            </>
          ) : (
            <p className="run-chart__note hardware__missing" role="note">
              {gpuNote ?? (gpuKind === "mps" ? "PyTorch has no way to ask how busy Apple's GPU is, so on a Mac it is not measured; the lab reads the GPU's memory only. macOS shows how busy it is in Activity Monitor: Window, then GPU History." : CUDA_NO_USE)}
            </p>
          )}
        </div>
      ) : null}
      <div className="run-chart-pair">
        <div className="run-chart">
          <h3 className="hardware__title">{folderLabel}</h3>
          <LineChart series={folder} xLabel="Step" yLabel={`${folderLabel} (${folderUnit.unit})`} selectedMarkers={selectedMarkers} height={150} />
          <p className="run-chart__note">{externalWeights ? `Includes the local run records and the recorded size of weights on ${externalWeights}.`
            : encoder ? "The folder holds the run records and full checkpoints." : "The folder grows with each checkpoint and snapshot."} The dots are measurements taken at the start, every 30 seconds and once more when the run ends.</p>
        </div>
        <div className="run-chart">
          <h3 className="hardware__title">Free disk</h3>
          <LineChart series={disk} xLabel="Step" yLabel={`Free disk (${diskUnit.unit})`} selectedMarkers={selectedMarkers} formatY={formatFine} height={150} />
          {encoder ? <p className="run-chart__note">Free space on {externalWeights ?? "the lab data drive"}, where the encoder saves its full checkpoints.</p>
            : <p className="run-chart__note">Free space on the disk holding {externalWeights ?? "Lab data folder"}, where this run saves its checkpoints and snapshots. Once it knows a checkpoint’s size, the lab warns below three checkpoints’ worth of space and requests a stop below two. The GPT tries to save any unsaved steps.</p>}
        </div>
      </div>
    </>
  );
});

export interface HardwareProps {
  run: RunInfo;
  /** The run's steps, for the speed; empty before the first. */
  steps: RunStepRow[];
  selectedMarkers?: ChartMarker[];
  includeSpeed?: boolean;
}

/** Keep same-step samples distinct and report neighbouring coordinates when no sample matches. */
function HardwareReadings({ rows, marker }: { rows: RunHardwareRow[]; marker: ChartMarker }) {
  let previous = Number.NEGATIVE_INFINITY;
  let next = Number.POSITIVE_INFINITY;
  const exact = [];
  for (const row of rows) {
    if (row.step === marker.x) exact.push(row);
    else if (row.step < marker.x) previous = Math.max(previous, row.step);
    else next = Math.min(next, row.step);
  }
  const found = exact.length ? exact : rows.filter(row => row.step === previous || row.step === next);
  const heading = `Hardware readings for ${marker.label.toLowerCase()} ${formatCount(marker.x)}`;
  const cell = (value: number | null | undefined) => value != null && Number.isFinite(value) ? String(value) : "Unavailable";
  return <details className="run-chart__detail">
    <summary>{heading}</summary>
    <p>{exact.length ? "These readings were labelled with this step by the sampler."
      : "There is no reading labelled with this step. The table shows any closest earlier and later samples."}</p>
    <p>Each step is the last update reported when the sample was taken. The readings describe the lab process or machine at that instant.</p>
    {found.length > 20 && <p>Showing the last 20 of {formatCount(found.length)} samples at these steps.</p>}
    <TableScroll label={heading}>
      <table className="data-table">
        <caption className="visually-hidden">{heading}</caption>
        <thead><tr>{["Measured step", "Unix time (s)", "Session", "Process CPU (%)", "Process RSS (bytes)",
          "Available system RAM (bytes)", "Total system RAM (bytes)", "GPU tensors (bytes)", "GPU reserved or driver (bytes)", "Whole GPU busy (%)"]
          .map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
        <tbody>{found.slice(-20).map((row, index) => <tr key={`${row.session}-${row.t}-${index}`}>
          <th scope="row">{formatCount(row.step)}</th>
          <td className="num">{cell(row.t)}</td>
          <td>{row.session ?? "Unavailable"}</td>
          <td className="num">{cell(row.cpu_percent)}</td>
          <td className="num">{cell(row.rss_bytes)}</td>
          <td className="num">{cell(row.system_free_bytes)}</td>
          <td className="num">{cell(row.system_total_bytes)}</td>
          <td className="num">{cell(row.gpu?.allocated_bytes)}</td>
          <td className="num">{cell(row.gpu?.reserved_bytes)}</td>
          <td className="num">{cell(row.gpu?.utilisation)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </details>;
}

export function Hardware({ run, steps, selectedMarkers, includeSpeed = true }: HardwareProps) {
  const hardware = useRunHardware(run.id);
  const encoder = isEncoderRun(run);
  const live = isActive(run);
  const placed = typeof run.config.checkpoint_location_id === "string" && run.config.checkpoint_location_id !== "local";
  const externalWeights = placed ? String(run.config.checkpoint_location_name || run.config.checkpoint_location_id) : null;
  const rows = hardware.data;
  const device = run.hardware_summary?.device ?? lastOf(rows ?? [], row => row.gpu?.kind)
    ?? (run.config.device === "cpu" && rows?.length ? "cpu" : "unknown");
  const summary = useMemo(
    () => (!live && run.hardware_summary ? run.hardware_summary : summariseSoFar(
            rows ?? [],
            steps,
            run.hardware_summary?.device ?? device,
            run.hardware_summary?.duration_s ?? 0,
            run.hardware_summary?.session ?? null,
            run.hardware_summary?.duration_incomplete,
          )),
    [live, run.hardware_summary, rows, steps, device],
  );

  let body;
  if (rows === undefined) {
    body = hardware.isError ? <ErrorState error={hardware.error} retry={() => void hardware.refetch()} /> : <Loading label="Loading the hardware readings" />;
  } else if (rows.length === 0) {
    body = (
      <>
        {run.hardware_summary && <Figures summary={summary} live={live} rows={rows} encoder={encoder} />}
        <Empty
          title={live ? "No readings yet" : "No hardware readings"}
          hint={live ? "While the sampler is running, it takes a reading every two seconds." : "The lab did not record any hardware samples for this run."}
        />
      </>
    );
  } else {
    body = (
      <>
        {hardware.isError ? <ErrorState error={hardware.error} retry={() => void hardware.refetch()} /> : null}
        <Figures summary={summary} live={live} rows={rows} encoder={encoder} />
        <HardwareCharts rows={rows} steps={steps} externalWeights={externalWeights} encoder={encoder}
          selectedMarkers={selectedMarkers} recordedDevice={device} includeSpeed={includeSpeed} live={live} />
        {selectedMarkers?.map(marker => <HardwareReadings key={marker.x} rows={rows} marker={marker} />)}
      </>
    );
  }
  return (
    <div className="hardware">
      <h2 className="section__title">Hardware</h2>
      {body}
      <SeeElsewhere topic="hardware" />
    </div>
  );
}
