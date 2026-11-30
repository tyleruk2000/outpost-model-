/**
 * The header's hardware meter: while a run trains (or is paused), how much of the
 * processor and memory the lab is using, and of the GPU's memory where there is one.
 * Hidden when nothing trains.
 *
 * It asks `GET /api/hardware` once for the reading and the run's device, then takes
 * each `run.hardware` event (one every two seconds) as the new reading. The numbers
 * are text; the small bars beside them only repeat them, and a sentence says the whole
 * reading for screen readers.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { useLiveEvents } from "../api/events";
import { activeRun, readOnlyRunsQuery, runsQuery } from "../api/queries";
import type { LabEvent, LiveHardware, RunInfo } from "../api/types";
import { formatBytes } from "../components/format";

const percents = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

/** Query keys start with the feature name: this one is the machine's hardware now. */
export const liveHardwareKey = ["hardware", "live"] as const;

function liveHardwareQuery() {
  return {
    queryKey: liveHardwareKey,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<LiveHardware>("/api/hardware", { signal }),
  };
}

/** A fraction from 0 to 1 for a bar, or null when either side is missing. */
function share(part: number | null | undefined, whole: number | null | undefined): number | null {
  if (part === null || part === undefined || !whole) return null;
  return Math.max(0, Math.min(1, part / whole));
}

function Gauge({ label, value, fraction, title }: { label: string; value: string; fraction: number | null; title: string }) {
  return (
    <span className="meter__gauge" title={title}>
      <span className="meter__label" aria-hidden="true">
        {label}
      </span>
      <span className="meter__value" aria-hidden="true">
        {value}
      </span>
      {fraction !== null ? (
        <span className="meter__bar" aria-hidden="true">
          <span className="meter__fill" style={{ inlineSize: `${fraction * 100}%` }} />
        </span>
      ) : null}
    </span>
  );
}

/** The meter's reading in one sentence, for screen readers and the tooltip. */
export function describeReading(reading: LiveHardware): string {
  const parts: string[] = [];
  if (reading.cpu_percent !== null) parts.push(`${percents.format(reading.cpu_percent)}% of the processor`);
  if (reading.rss_bytes !== null) {
    const of = reading.system_total_bytes ? ` of ${formatBytes(reading.system_total_bytes)}` : "";
    parts.push(`${formatBytes(reading.rss_bytes)} of memory${of}`);
  }
  const gpu = reading.gpu;
  if (gpu && gpu.allocated_bytes !== null) {
    const of = gpu.total_bytes ? ` of ${formatBytes(gpu.total_bytes)}` : "";
    parts.push(`${formatBytes(gpu.allocated_bytes)} of GPU memory${of}`);
  }
  if (parts.length === 0) return "The lab cannot read what the machine is doing.";
  const last = parts.pop() as string;
  return `The lab is using ${parts.length ? `${parts.join(", ")} and ${last}` : last}.`;
}

function Reading() {
  const client = useQueryClient();
  const reading = useQuery(liveHardwareQuery());
  useLiveEvents((event: LabEvent) => {
    if (event.type !== "run.hardware") return;
    client.setQueryData<LiveHardware>(liveHardwareKey, (previous) => {
      const { type: _type, run_bytes: _runBytes, ...sample } = event;
      return { ...sample, run_id: event.run_id, device: previous?.run_id === event.run_id ? previous.device : null };
    });
  });

  if (reading.isPending) {
    return <span className="header-item__value header-item__value--quiet">…</span>;
  }
  if (reading.isError) {
    return (
      <span className="header-item__value header-item__value--quiet" title={reading.error.message}>
        Hardware not read
      </span>
    );
  }
  const now = reading.data;
  const sentence = describeReading(now);
  const gpu = now.gpu;
  return (
    <>
      <span className="visually-hidden">{sentence}</span>
      {now.cpu_percent !== null ? (
        <Gauge label="CPU" value={`${percents.format(now.cpu_percent)}%`} fraction={now.cpu_percent / 100} title="The lab's share of the whole processor" />
      ) : null}
      {now.rss_bytes !== null ? (
        <Gauge
          label="RAM"
          value={formatBytes(now.rss_bytes)}
          fraction={share(now.rss_bytes, now.system_total_bytes)}
          title={now.system_total_bytes ? `The lab's memory, of ${formatBytes(now.system_total_bytes)} in the machine` : "The lab's memory"}
        />
      ) : null}
      {gpu && gpu.allocated_bytes !== null ? (
        <Gauge
          label="GPU"
          value={formatBytes(gpu.allocated_bytes)}
          fraction={share(gpu.allocated_bytes, gpu.total_bytes)}
          title={gpu.total_bytes ? `GPU memory held by the lab's tensors, of ${formatBytes(gpu.total_bytes)}` : "GPU memory held by the lab's tensors"}
        />
      ) : null}
    </>
  );
}

/** The meter, while a run trains or is paused; nothing otherwise. */
export function HardwareMeter({ readOnly = false }: { readOnly?: boolean }) {
  const runs = useQuery<RunInfo[]>(readOnly ? readOnlyRunsQuery : runsQuery);
  const run = activeRun(runs.data);
  if (!run || (run.status !== "running" && run.status !== "paused")) return null;
  return (
    <div className="header-item meter" role="group" aria-label="Hardware now">
      <Reading />
    </div>
  );
}
