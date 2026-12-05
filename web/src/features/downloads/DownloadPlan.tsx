import { useState } from "react";
import { Link } from "react-router";
import type { DownloadPlan } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { speedLabel, stateLabel, timeLeft } from "./format";
import { usePlan } from "./queries";

type QueueItem = DownloadPlan["queue"][number];

const forecastLabel = "Transfer forecast by file";

function secondsFromNow(seconds: number | null) {
  return seconds === null ? "Unknown" : `${formatCount(seconds)} s`;
}

function QueueTimeline({ queue }: { queue: QueueItem[] }) {
  const [selectedId, select] = useState<string>();
  const selected = queue.find(item => item.id === selectedId) ?? queue[0];
  const horizon = queue.reduce((last, item) => Math.max(last, item.finishes_in_seconds ?? 0), 0);
  return <>
    <ul className="dl-meta dl-forecast-key">
      <li>Choose a file to highlight its row. Times are estimated seconds from now.</li>
      {horizon > 0 && <li>From now to {secondsFromNow(horizon)}, each bar starts at the expected start. Its length shows the expected duration.</li>}
      <li>Unknown times have no bar. File checks and dataset preparation are separate.</li>
    </ul>
    <TableScroll label={forecastLabel}>
      <table className="data-table dl-forecast-table">
        <caption>{forecastLabel}</caption>
        <thead><tr>
          <th scope="col">File and timeline</th><th scope="col">Status</th>
          <th scope="col">Expected start</th><th scope="col">Expected transfer end</th>
          <th scope="col">Bytes left</th><th scope="col">File details</th>
        </tr></thead>
        <tbody>{queue.map(item => {
          const title = item.title || item.id;
          const outside = item.phase === "paused" || item.phase === "attention";
          const verifying = item.state === "verifying";
          const starts = item.starts_in_seconds;
          const finishes = item.finishes_in_seconds;
          const current = item.id === selected?.id;
          const expectedStart = outside ? "Outside forecast" : verifying ? "Already started" : secondsFromNow(starts);
          const expectedEnd = outside ? "Outside forecast" : verifying ? "Transfer finished" : secondsFromNow(finishes);
          return <tr key={item.id} aria-current={current ? "true" : undefined}>
            <th scope="row">
              <button type="button" className="button button--small dl-forecast-pick" data-no-explain="selection" aria-label={`Select ${title}`}
                aria-pressed={current} onClick={() => select(item.id)}>
                <span>{title}{current && <small className="dl-forecast-selected">Selected
                  {!outside && !verifying && ` · ${expectedStart} → ${expectedEnd}`}</small>}</span>
                {horizon > 0 && !outside && !verifying && starts !== null && finishes !== null &&
                  <span className="dl-timeline" aria-hidden="true"><span style={{
                    marginInlineStart: `${100 * starts / horizon}%`,
                    inlineSize: `${100 * (finishes - starts) / horizon}%`,
                  }} /></span>}
              </button>
            </th>
            <td className="dl-forecast-state">{stateLabel(item.state)}</td>
            <td className="num">{expectedStart}</td>
            <td className="num">{expectedEnd}</td>
            <td className="num">{item.remaining_bytes === null ? "Unknown" : formatCount(item.remaining_bytes)}</td>
            <td><Link to={`/downloads/${encodeURIComponent(item.id)}`} aria-label={`Open details for ${title}`}>Open details</Link></td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
  </>;
}

function DiskSpace({ disk }: { disk: DownloadPlan["disk"] }) {
  if (disk.free_bytes === null || disk.free_after_bytes === null) {
    return <p className="dl-meta">Free disk space is unknown. The minimum reserve is {formatBytes(disk.reserve_bytes)}.</p>;
  }
  if (!disk.enough) {
    const shortfall = disk.reserve_bytes - disk.free_after_bytes;
    return <p className="dl-problem num">
      {formatCount(disk.free_bytes)} bytes free minus {formatCount(disk.pending_bytes)} bytes of known writes leaves {formatCount(disk.free_after_bytes)} bytes.
      The minimum reserve is {formatCount(disk.reserve_bytes)} bytes. The queue is {formatCount(shortfall)} {shortfall === 1 ? "byte" : "bytes"} short.
    </p>;
  }
  return <p className="dl-meta">
    {formatBytes(disk.free_bytes)} free on disk now. About {formatBytes(disk.free_after_bytes)} left after planned writes of known size.
    The minimum disk reserve is <span className="num">{formatBytes(disk.reserve_bytes)}</span>. A training run can require more.
  </p>;
}

export function DownloadPlanPanel() {
  const query = usePlan();
  const plan = query.data;
  return (
    <section className="dl-section" aria-labelledby="download-plan">
      <h2 id="download-plan">Download plan</h2>
      {query.isPending && <Loading label="Loading the plan" />}
      {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
      {plan && <>
        {plan.queue.length === 0 ? <Empty title="No downloads in the queue" /> : <>
          <dl className="dl-facts">
            <div>
              <dt>Left in active and queued downloads</dt>
              <dd>{formatBytes(plan.remaining_bytes)}{plan.unknown_sizes > 0 && ` + ${formatCount(plan.unknown_sizes)} of unknown size`}</dd>
            </div>
            <div>
              <dt>{plan.basis === "measured" ? "Measured total speed used for estimates" :
                plan.basis === "limit" ? "Configured speed limit used for estimates" : "Speed used for estimates"}</dt>
              <dd>{plan.assumed_bytes_per_second === null ? "Unknown" : speedLabel(plan.assumed_bytes_per_second)}</dd>
            </div>
            <div>
              <dt>Estimated transfer time</dt>
              <dd>{plan.finishes_in_seconds === null ? "Unknown" : timeLeft(plan.finishes_in_seconds)}</dd>
            </div>
          </dl>
          <p className="dl-meta">Active transfers share the speed used for the forecast. New readings can change the estimate.</p>
          <QueueTimeline queue={plan.queue} />
        </>}
        <div><h3>Local download drive</h3><DiskSpace disk={plan.disk} /></div>
      </>}
    </section>
  );
}
