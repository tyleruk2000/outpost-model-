/**
 * The learning rate the person's run actually used at every update, as it recorded it
 * (`GET /api/runs/{id}/metrics`, each `run.step` row's `lr`), drawn by the shared
 * `LineChart`, with its peak and its last value written out.
 */
import { useQuery } from "@tanstack/react-query";
import type { RunInfo, RunStepRow } from "../../../api/types";
import { formatLearningRate } from "../../../components/format";
import { LineChart } from "../../../components/LineChart";
import { ErrorState, Loading } from "../../../components/StateViews";
import { runMetrics } from "../labData";
import { figure } from "./OneUpdate";

/** The update with the highest recorded learning rate (the first, if several tie), and the last update's rate as a share of it. */
export function schedulePoints(rows: readonly Pick<RunStepRow, "step" | "lr">[]) {
  const peak = rows.reduce<Pick<RunStepRow, "step" | "lr"> | undefined>((best, row) => !best || row.lr > best.lr ? row : best, undefined);
  const last = rows.at(-1);
  return { peak, last, share: peak && last && peak.lr > 0 ? last.lr / peak.lr : undefined };
}

export function metricsQuery(run: RunInfo) {
  return {
    queryKey: ["courses", "metrics", run.id, run.step] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => runMetrics(run, signal),
    retry: false,
  };
}

/** `peak`: write out the peak and the last update's rate; without it the person finds the peak on the chart. */
export function Schedule({ run, peak: showPeak }: { run: RunInfo; peak: boolean }) {
  const metrics = useQuery(metricsQuery(run));
  if (metrics.isPending) return <Loading label="Reading your run's updates" />;
  if (metrics.isError) return <ErrorState error={metrics.error} retry={() => void metrics.refetch()} />;
  const rows = metrics.data.steps;
  const { peak, last, share } = schedulePoints(rows);
  if (!peak || !last) return <p className="course-widget__note">Your run has recorded no update yet.</p>;
  return <figure className="course-widget">
    <LineChart series={[{ name: "Learning rate", points: rows.map(row => ({ x: row.step, y: row.lr })) }]} xLabel="Update" yLabel="Learning rate" height={160}
      formatY={formatLearningRate} {...(showPeak ? { markers: [{ x: peak.step, label: "Peak" }], labelMarkers: true } : {})} />
    <figcaption>The learning rate your newest run trained from scratch used at each of its {rows.length.toLocaleString("en-GB")} updates, as it recorded them; its warm-up setting is <span className="num">{String(run.config.warmup_steps ?? "not recorded")}</span> updates.
      {" "}Focus the chart and use the arrow keys to read each update's value.
      {showPeak && <>{" "}Its peak, <span className="num">{formatLearningRate(peak.lr)}</span>, was at update <span className="num">{peak.step.toLocaleString("en-GB")}</span>; at its last update, <span className="num">{last.step.toLocaleString("en-GB")}</span>, it was <span className="num">{formatLearningRate(last.lr)}</span>{share === undefined ? "" : <>, <span className="num">{figure(share, 3)}</span> of the peak</>}.</>}</figcaption>
  </figure>;
}
