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

import { memo, useMemo } from "react";
import type { HardwareSummary, RunHardwareRow, RunInfo, RunStepRow } from "../../api/types";
import type { Point } from "../../components/chart";
import { byteUnit, formatBytes, formatCount } from "../../components/format";
import { LineChart } from "../../components/LineChart";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { formatDuration } from "../train/estimate";
import { summariseSoFar, useRunHardware } from "./hardware";
import { isActive } from "./queries";

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
// Free disk changes by megabytes against tens of gigabytes: its axis needs the decimals.
const fineSizes = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 3 });
const formatFine = (value: number) => fineSizes.format(value);
const percents = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

const CUDA_NO_USE =
  "How busy the card is and its temperature come from NVIDIA's nvidia-smi program, which was not found or did not answer, so they are not shown.";

/** One point per reading that has the figure `read` picks, in `divisor`s of it. */
function points(rows: RunHardwareRow[], read: (row: RunHardwareRow) => number | null | undefined, divisor = 1): Point[] {
  const found: Point[] = [];
  for (const row of rows) {
    const value = read(row);
    if (value !== null && value !== undefined) found.push({ x: row.step, y: value / divisor });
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

const DEVICE_NAMES: Record<string, string> = { cpu: "the CPU", mps: "Apple's GPU (mps)", cuda: "an NVIDIA GPU (cuda)" };

function Figures({ summary, live, rows }: { summary: HardwareSummary; live: boolean; rows: RunHardwareRow[] }) {
  const peak = (what: string) => (live ? `${what[0]?.toUpperCase()}${what.slice(1)}, peak so far` : `Peak ${what}`);
  const threads = lastOf(rows, (row) => row.threads);
  const temperature = lastOf(rows, (row) => row.gpu?.temperature_c);
  return (
    <dl className="hardware-figures">
      <div>
        <dt>Device</dt>
        <dd>{DEVICE_NAMES[summary.device] ?? summary.device}</dd>
      </div>
      <div>
        <dt>{live ? "Training for" : "Time training"}</dt>
        <dd className="num">{formatDuration(summary.duration_s)}</dd>
      </div>
      <div>
        <dt>Mean speed</dt>
        <dd className="num">{summary.mean_tokens_per_s !== null ? `${speeds.format(summary.mean_tokens_per_s)} tokens/s` : "no steps yet"}</dd>
      </div>
      <div>
        <dt>{peak("process memory")}</dt>
        <dd className="num">{summary.peak_rss_bytes !== null ? formatBytes(summary.peak_rss_bytes) : "not read"}</dd>
      </div>
      <div>
        <dt>{peak("GPU memory")}</dt>
        <dd className="num">{summary.peak_gpu_bytes !== null ? formatBytes(summary.peak_gpu_bytes) : summary.device === "cpu" ? "no GPU used" : "not read"}</dd>
      </div>
      {threads !== null ? (
        <div>
          <dt>Threads</dt>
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
  rows: RunHardwareRow[];
  steps: RunStepRow[];
}

/** The charts alone, from the readings and steps given. */
export const HardwareCharts = memo(function HardwareCharts({ rows, steps }: HardwareChartsProps) {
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
  const gpuNote = lastOf(rows, (row) => row.gpu?.note);
  const gpuTotal = lastOf(rows, (row) => row.gpu?.total_bytes);
  const gpuUnit = byteUnit(Math.max(gpuTotal ?? 0, largest(rows, (row) => row.gpu?.reserved_bytes ?? row.gpu?.allocated_bytes)));
  const gpuMemory = useMemo(
    () => [
      { name: "Held by tensors", points: points(rows, (row) => row.gpu?.allocated_bytes, gpuUnit.divisor), colour: 3 },
      { name: "Set aside for the lab", points: points(rows, (row) => row.gpu?.reserved_bytes, gpuUnit.divisor), colour: 3, faint: true },
    ],
    [rows, gpuUnit.divisor],
  );
  const gpuReferences = useMemo(() => {
    if (gpuTotal === null) return [];
    const label = gpuKind === "mps" ? `Metal's recommended most, ${formatBytes(gpuTotal)}` : `the card's memory, ${formatBytes(gpuTotal)}`;
    return [{ y: gpuTotal / gpuUnit.divisor, label }];
  }, [gpuTotal, gpuKind, gpuUnit.divisor]);
  const gpuUse = useMemo(() => [{ name: "GPU busy", points: points(rows, (row) => row.gpu?.utilisation), colour: 6 }], [rows]);
  const hasGpuUse = (gpuUse[0]?.points.length ?? 0) > 0;

  const folderUnit = byteUnit(largest(rows, (row) => row.run_bytes));
  const folder = useMemo(() => [{ name: "Run folder", points: points(rows, (row) => row.run_bytes, folderUnit.divisor), colour: 7, dots: true }], [rows, folderUnit.divisor]);
  const diskUnit = byteUnit(largest(rows, (row) => row.disk_free_bytes));
  const disk = useMemo(() => [{ name: "Free disk", points: points(rows, (row) => row.disk_free_bytes, diskUnit.divisor), colour: 8 }], [rows, diskUnit.divisor]);
  const threads = lastOf(rows, (row) => row.threads);

  return (
    <>
      <div className="run-chart-pair">
        <div className="run-chart">
          <h3 className="hardware__title">Speed</h3>
          <LineChart series={speed} xLabel="Step" yLabel="Tokens per second" height={170} />
        </div>
        <div className="run-chart">
          <h3 className="hardware__title">Processor</h3>
          <LineChart series={processor} xLabel="Step" yLabel="Processor use (% of the whole machine)" height={170} />
          <p className="run-chart__note">
            How much of all the processor's cores the lab kept busy
            {threads !== null ? `, with ${formatCount(threads)} threads` : ""}. 100% would be every core, all the time.
          </p>
        </div>
      </div>
      <div className="run-chart-pair">
        <div className="run-chart">
          <h3 className="hardware__title">Memory</h3>
          <LineChart series={memory} xLabel="Step" yLabel={`Memory (${memoryUnit.unit})`} references={memoryReferences} height={170} />
          <p className="run-chart__note">The dashed line is all the machine's memory. A large part of what the lab's process holds is PyTorch and the lab itself, before any model.</p>
        </div>
        {gpuKind !== null ? (
          <div className="run-chart">
            <h3 className="hardware__title">GPU memory</h3>
            <LineChart series={gpuMemory} xLabel="Step" yLabel={`GPU memory (${gpuUnit.unit})`} references={gpuReferences} height={170} />
            <p className="run-chart__note">
              {gpuKind === "mps"
                ? "On a Mac the GPU shares the machine's memory, so this is part of the memory beside it too. The dashed line is what Metal recommends one program use at most."
                : "The dashed line is all the card's memory. PyTorch keeps memory it has freed set aside to use again, so what is set aside is above what tensors hold."}
            </p>
          </div>
        ) : (
          <div className="run-chart">
            <h3 className="hardware__title">GPU memory</h3>
            <p className="run-chart__note">This run trained on the CPU, so there is no GPU memory to show: the model lives in the memory beside this.</p>
          </div>
        )}
      </div>
      {gpuKind !== null ? (
        <div className="run-chart">
          <h3 className="hardware__title">How busy the GPU was</h3>
          {hasGpuUse ? (
            <LineChart series={gpuUse} xLabel="Step" yLabel="GPU busy (%)" height={150} />
          ) : (
            <p className="run-chart__note hardware__missing" role="note">
              {gpuKind === "mps" ? (gpuNote ?? "Apple's GPU does not report how busy it is.") : CUDA_NO_USE}
            </p>
          )}
        </div>
      ) : null}
      <div className="run-chart-pair">
        <div className="run-chart">
          <h3 className="hardware__title">Run folder</h3>
          <LineChart series={folder} xLabel="Step" yLabel={`Run folder (${folderUnit.unit})`} height={150} />
          <p className="run-chart__note">Measured every 30 seconds (the dots): it grows with each checkpoint and snapshot.</p>
        </div>
        <div className="run-chart">
          <h3 className="hardware__title">Free disk</h3>
          <LineChart series={disk} xLabel="Step" yLabel={`Free disk (${diskUnit.unit})`} formatY={formatFine} height={150} />
          <p className="run-chart__note">On the disk holding the run folder. Below two checkpoints' worth the lab warns; below one it stops the run, keeping its last checkpoint.</p>
        </div>
      </div>
    </>
  );
});

export interface HardwareProps {
  run: RunInfo;
  /** The run's steps, for the speed; empty before the first. */
  steps: RunStepRow[];
}

export function Hardware({ run, steps }: HardwareProps) {
  const hardware = useRunHardware(run.id);
  const live = isActive(run);
  const rows = hardware.data;
  const device = typeof run.config.device === "string" && run.config.device !== "auto" ? run.config.device : (lastOf(rows ?? [], (row) => row.gpu?.kind) ?? "cpu");
  const summary = useMemo(
    () => (!live && run.hardware_summary ? run.hardware_summary : summariseSoFar(rows ?? [], steps, run.hardware_summary?.device ?? device)),
    [live, run.hardware_summary, rows, steps, device],
  );

  let body;
  if (rows === undefined) {
    body = hardware.isError ? <ErrorState error={hardware.error} retry={() => void hardware.refetch()} /> : <Loading label="Loading the hardware readings" />;
  } else if (rows.length === 0) {
    body = (
      <Empty
        title={live ? "No readings yet" : "No hardware readings"}
        hint={live ? "The first arrives within two seconds of the run starting, and one every two seconds after." : "This run was trained before the lab recorded what the machine was doing."}
      />
    );
  } else {
    body = (
      <>
        {hardware.isError ? <ErrorState error={hardware.error} retry={() => void hardware.refetch()} /> : null}
        <Figures summary={summary} live={live} rows={rows} />
        <HardwareCharts rows={rows} steps={steps} />
      </>
    );
  }
  return (
    <div className="hardware">
      <h2 className="section__title">Hardware</h2>
      {body}
    </div>
  );
}
