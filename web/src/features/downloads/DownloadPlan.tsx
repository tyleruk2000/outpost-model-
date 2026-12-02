import { Link } from "react-router";
import type { DownloadPlan } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { speedLabel, stateLabel, timeLeft } from "./format";
import { usePlan } from "./queries";

type QueueItem = DownloadPlan["queue"][number];

function forecast(item: QueueItem) {
  if (item.phase === "paused" || item.phase === "attention") return "Outside the forecast";
  if (item.state === "verifying") return "Transfer finished";
  const parts = [];
  if (item.phase === "waiting" && item.starts_in_seconds !== null) {
    parts.push(item.starts_in_seconds > 0 ? `Starts in about ${timeLeft(item.starts_in_seconds)}` : "Next available slot");
  }
  parts.push(item.finishes_in_seconds === null ? "Finish time unknown" : `Transfer ends in about ${timeLeft(item.finishes_in_seconds)}`);
  return parts.join(" · ");
}

function QueueTimeline({ queue }: { queue: QueueItem[] }) {
  const horizon = queue.reduce((last, item) => Math.max(last, item.finishes_in_seconds ?? 0), 0);
  return <>
    {horizon > 0 && <p className="dl-meta">Each row is one file. Across is estimated time from now to {timeLeft(horizon)}. A bar starts where the transfer is expected to begin, and its length shows how long it may run. A row with unknown dates has no bar.</p>}
    <ul className="dl-rows">
    {queue.map((item) => (
      <li className="dl-forecast" key={item.id}>
        <Link to={`/downloads/${encodeURIComponent(item.id)}`}>{item.title || item.id}</Link>
        <span>{stateLabel(item.state)}</span>
        <span className="num">{forecast(item)}</span>
        {horizon > 0 && item.starts_in_seconds !== null && item.finishes_in_seconds !== null && (
          <span className="dl-timeline" aria-hidden="true">
            <span style={{
              marginInlineStart: `${100 * item.starts_in_seconds / horizon}%`,
              inlineSize: `${100 * (item.finishes_in_seconds - item.starts_in_seconds) / horizon}%`,
            }} />
          </span>
        )}
      </li>
    ))}
    </ul>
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
              <dt>{plan.basis === "limit" ? "Speed limit used for estimate" : "Measured speed"}</dt>
              <dd>{plan.assumed_bytes_per_second === null ? "Unknown" : speedLabel(plan.assumed_bytes_per_second)}</dd>
            </div>
            <div>
              <dt>Estimated transfer time</dt>
              <dd>{plan.finishes_in_seconds === null ? "Unknown" : timeLeft(plan.finishes_in_seconds)}</dd>
            </div>
          </dl>
          <p className="dl-meta">The plan divides its assumed total speed equally among active transfers. It shows when known transfers might fit in the queue. Changes in speed, unknown sizes and later file checks can change when a file is ready.</p>
          <QueueTimeline queue={plan.queue} />
        </>}
        <div><h3>Local download drive</h3><DiskSpace disk={plan.disk} /></div>
      </>}
    </section>
  );
}
