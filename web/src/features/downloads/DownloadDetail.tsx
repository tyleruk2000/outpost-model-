/** One download's record, adapted from Outpost's download page. */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useEffect } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { ApiError, api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { Download, DownloadDetailData } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { LineChart } from "../../components/LineChart";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { formatValue } from "../../components/chart";
import { formatBytes } from "../../components/format";
import { guideHref } from "../guides/guideSlugs";
import { DownloadControls } from "./DownloadControls";
import { speedLabel, stateLabel, timeLeft } from "./format";
import "./download-detail.css";

const dateWithSeconds = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "medium" });
const SAMPLE_REFRESH_MS = 4000;

function Timestamp({ value }: { value: string }) {
  const at = Date.parse(value);
  return <time dateTime={value} className="num">{Number.isFinite(at) ? dateWithSeconds.format(at) : value}</time>;
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

function liveSamples(download: Download | undefined) {
  return !download?.damaged && (download?.state === "running" || download?.state === "verifying");
}

function useDownloadDetail(id: string) {
  const client = useQueryClient();
  const queryKey = ["downloads", "detail", id] as const;
  const query = useQuery({
    queryKey,
    queryFn: ({ signal }) => api.get<DownloadDetailData>(`/api/downloads/${encodeURIComponent(id)}`, { signal }),
  });
  const refresh = () => void client.invalidateQueries({ queryKey, exact: true });
  const sampling = liveSamples(query.data?.download);

  useEffect(() => {
    if (!sampling) return;
    // The detail endpoint carries the saved samples. The timer is independent of
    // progress events, which would restart a query refetch interval on every update.
    const timer = window.setInterval(() => {
      if (!document.hidden) void client.refetchQueries({ queryKey: ["downloads", "detail", id], exact: true }, { cancelRefetch: false });
    }, SAMPLE_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [client, id, sampling]);

  useLiveEvents((event) => {
    if (event.type === "download.removed" && event.download_id === id) refresh();
    const state = client.getQueryState<DownloadDetailData>(queryKey);
    if (event.type === "downloads.settings" && state?.isInvalidated === false && state.status === "success") {
      client.setQueryData<DownloadDetailData>(queryKey, (detail) => detail && ({
        ...detail, rate_limit_bytes_per_second: event.settings.rate_limit_bytes_per_second,
      }));
    }
    if (event.type !== "download.updated" || event.download_id !== id) return;
    const detail = state?.data;
    const next = event.download;
    if (!detail) return;
    const previous = detail.download;
    if (previous.updated_at && next.updated_at && previous.updated_at > next.updated_at) return;
    // A paused worker can publish again after closing the file and saving its last sample.
    const settledPause = next.state === "paused";
    if (previous.state !== next.state || previous.placed !== next.placed || previous.damaged !== next.damaged || settledPause) refresh();
    else if (state.status === "success" && !state.isInvalidated) client.setQueryData<DownloadDetailData>(queryKey, { ...detail, download: next });
  }, { onResync: refresh });

  return query;
}

function SpeedHistory({ detail }: { detail: DownloadDetailData }) {
  const { timing, speed_history: history, rate_limit_bytes_per_second: limit } = detail;
  const first = history[0];
  const started = timing?.started_at ? Date.parse(timing.started_at) / 1000 : NaN;
  const origin = Number.isFinite(started) ? started : first?.t ?? 0;
  const peak = Math.max(...history.map((point) => point.bytes_per_second), 0);
  const scale = peak >= 1e9 ? { divisor: 1e9, unit: "GB" } : peak >= 1e6 ? { divisor: 1e6, unit: "MB" }
    : peak >= 1e3 ? { divisor: 1e3, unit: "kB" } : { divisor: 1, unit: "B" };
  const points = history.map(({ t, bytes_per_second }) => ({ x: t - origin, y: bytes_per_second / scale.divisor }));

  return (
    <section className="section download-detail__section download-detail__speed" aria-labelledby="download-speed">
      <h2 id="download-speed" className="section__title">Speed over time</h2>
      {first ? (
        <>
          <p className="section__note">Seconds since {Number.isFinite(started) ? "the download first started" : "the first reading"}.</p>
          <LineChart
            series={[{ name: "Speed", points, dots: points.length === 1 }]}
            xLabel="Elapsed seconds"
            yLabel={`Speed (${scale.unit}/s)`}
            formatX={formatValue}
          />
          <dl className="facts download-detail__figures">
            {timing?.average_bytes_per_second != null ? <Fact label="Average while moving"><span className="num">{speedLabel(timing.average_bytes_per_second)}</span></Fact> : null}
            {timing?.peak_bytes_per_second != null ? <Fact label="Peak speed"><span className="num">{speedLabel(timing.peak_bytes_per_second)}</span></Fact> : null}
            {limit !== null ? <Fact label="Current limit for all downloads"><span className="num">{speedLabel(limit)}</span></Fact> : null}
          </dl>
        </>
      ) : <p className="section__note">No speed readings yet</p>}
    </section>
  );
}

function CurrentStatus({ detail, onRemoved }: { detail: DownloadDetailData; onRemoved: () => void }) {
  const { download, timing, attempts } = detail;
  const { state, damaged, received_bytes: received, total_bytes: total, bytes_per_second: rate, eta_seconds: eta } = download;
  const ongoing = state !== "completed" && state !== "cancelled";
  const showProgress = !damaged && ongoing && ((total !== null && total > 0) || state === "running");
  const showMessage = download.message && download.message !== stateLabel(state);

  return (
    <section className="section download-detail__section" aria-labelledby="download-current">
      <div className="context-help-row">
        <h2 className="section__title" id="download-current">Current status</h2>
        {!damaged && <ContextHelp term="download stages">
          <p>The download waits in the queue, receives bytes and checks the file before it is marked complete.</p>
          <p>A strong version tag (ETag) or last-modified date helps the lab resume with the same version of the file.</p>
          <p>A checksum describes the file’s bytes. When the source publishes one, the lab compares it with the checksum of the received file.</p>
          {download.purpose && <p>After the file is checked, the dataset may still be building. See <Link to="/downloads">Tasks</Link> for that work.</p>}
          <Link to={guideHref("docs/downloads-and-tasks.md", "how-a-download-keeps-going")}>Read how a download keeps going</Link>
        </ContextHelp>}
      </div>
      <p role="status"><span className="status download-detail__status" data-state={state}>{damaged ? "Damaged record" : stateLabel(state)}</span></p>
      {showProgress ? (
        <progress className="download-detail__progress" aria-label="Download progress" value={total !== null && total > 0 ? received : undefined} max={total !== null && total > 0 ? total : undefined} />
      ) : null}
      {showMessage ? <p>{download.message}</p> : null}
      {download.error && !(showMessage && download.error.code === "retrying") ? (
        <ErrorState error={new ApiError({ status: 0, ...download.error })} />
      ) : null}
      {!damaged ? (
        <dl className="facts download-detail__figures">
          {state !== "cancelled" ? <Fact label="Received"><span className="num">{formatBytes(received)}{ongoing && total !== null ? ` of ${formatBytes(total)}` : ""}</span></Fact> : null}
          {rate !== null ? <Fact label="Current speed"><span className="num">{speedLabel(rate)}</span></Fact> : null}
          {eta !== null ? <Fact label="Time left"><span className="num">about {timeLeft(eta)}</span></Fact> : null}
          {timing ? <Fact label="Added"><Timestamp value={timing.created_at} /></Fact> : null}
          {timing?.started_at ? <Fact label="Started"><Timestamp value={timing.started_at} /></Fact> : null}
          {timing?.finished_at ? <Fact label={state === "cancelled" ? "Cancelled" : "Finished"}><Timestamp value={timing.finished_at} /></Fact> : null}
          {attempts?.next_attempt_at ? <Fact label="Next attempt"><Timestamp value={attempts.next_attempt_at} /></Fact> : null}
        </dl>
      ) : null}
      <DownloadControls download={download} onRemoved={onRemoved} />
    </section>
  );
}

function SavedFacts({ detail }: { detail: DownloadDetailData }) {
  const { download, source, integrity, destination } = detail;
  return (
    <div className="download-detail__facts">
      {source ? (
        <section className="section download-detail__section" aria-labelledby="download-source">
          <h2 className="section__title" id="download-source">Source</h2>
          <dl className="facts">
            <Fact label="Requested address"><code>{source.url}</code></Fact>
            {source.final_url && source.final_url !== source.url ? <Fact label="Final address"><code>{source.final_url}</code></Fact> : null}
            {source.served_by ? <Fact label="Sent by"><code>{source.served_by}</code></Fact> : null}
            {source.content_type ? <Fact label="File type"><code>{source.content_type}</code></Fact> : null}
            {source.etag ? <Fact label="Version tag (ETag)"><code>{source.etag}</code></Fact> : null}
            {source.last_modified ? <Fact label="Last changed there"><Timestamp value={source.last_modified} /></Fact> : null}
            {source.resumed_at !== null && source.resumed_at > 0 ? <Fact label="Resumed from"><span className="num">{formatBytes(source.resumed_at)}</span></Fact> : null}
          </dl>
        </section>
      ) : null}
      {integrity ? (
        <section className="section download-detail__section" aria-labelledby="download-integrity">
          <h2 className="section__title" id="download-integrity">File checks</h2>
          <dl className="facts">
            {integrity.expected_bytes !== null ? <Fact label="Expected size"><span className="num">{formatBytes(integrity.expected_bytes)}</span></Fact> : null}
            {integrity.size_ok !== null ? <Fact label="Size check">{integrity.size_ok ? "Matches the expected size" : "Does not match the expected size"}</Fact> : null}
            <Fact label="SHA-256 checksum">
              {integrity.verified === true ? "Matches the published checksum" : integrity.verified === false ? "Does not match the published checksum"
                : integrity.sha256_expected ? "Comparison unavailable" : "No published checksum"}
            </Fact>
            {integrity.sha256_expected ? <Fact label="Published checksum"><code>{integrity.sha256_expected}</code></Fact> : null}
            {integrity.sha256_actual ? <Fact label="Computed checksum"><code>{integrity.sha256_actual}</code></Fact> : null}
          </dl>
        </section>
      ) : null}
      {destination ? (
        <section className="section download-detail__section" aria-labelledby="download-destination">
          <h2 className="section__title" id="download-destination">Destination</h2>
          <dl className="facts">
            {download.location_name && <Fact label="Storage location">{download.location_name}{download.location_connected === false ? " · disconnected" : ""}</Fact>}
            <Fact label={download.location_name ? "Location folder" : "Data folder"}><code>{destination.data_dir}</code></Fact>
            {download.state === "cancelled" ? <Fact label="File">The partial file was removed.</Fact>
              : destination.placed === "removed" ? <Fact label="File">Removed after the dataset read it.</Fact>
              : <Fact label={download.state === "completed" ? "File path" : "File path when complete"}><code>{destination.placed_at ?? destination.file_path}</code></Fact>}
            {download.state !== "completed" && download.state !== "cancelled" ? <Fact label="Partial file path"><code>{destination.part_path}</code></Fact> : null}
            {download.purpose ? (
              <Fact label="Dataset"><Link to={`/datasets/${encodeURIComponent(download.purpose.dataset_id)}`} className="num">{download.purpose.dataset_id}</Link></Fact>
            ) : null}
          </dl>
        </section>
      ) : null}
    </div>
  );
}

function StatusHistory({ events }: { events: DownloadDetailData["events"] }) {
  return (
    <section className="section download-detail__section" aria-labelledby="download-history">
      <h2 className="section__title" id="download-history">Status history</h2>
      {events.length > 0 ? (
        <ol className="download-detail__history">
          {events.map(({ at, state, detail }, index) => (
            <li key={`${at}-${index}`}>
              <Timestamp value={at} />
              <div><strong>{stateLabel(state)}</strong>{detail ? <p>{detail}</p> : null}</div>
            </li>
          ))}
        </ol>
      ) : <p className="section__note">No status changes recorded</p>}
    </section>
  );
}

export function DownloadDetail() {
  const { id = "" } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const query = useDownloadDetail(id);
  const missing = query.error instanceof ApiError && query.error.code === "download_not_found";
  const detail = missing ? undefined : query.data;

  return (
    <Page title={detail?.download.title || "Download"} lede={<Link to="/downloads">All downloads and tasks</Link>}>
      {query.isPending ? <Loading label="Loading the download" /> : null}
      {missing ? <Empty title="Download not found" hint={query.error?.message} /> : null}
      {query.isError && !missing ? (
        <div className="section">
          {detail ? <p className="section__note">These details may be out of date.</p> : null}
          <ErrorState error={query.error} retry={() => void query.refetch()} />
        </div>
      ) : null}
      {detail ? (
        <div className="download-detail">
          <CurrentStatus key={id} detail={detail} onRemoved={() => navigate("/downloads", { replace: true })} />
          {!detail.download.damaged ? (
            <>
              <SpeedHistory detail={detail} />
              <StatusHistory events={detail.events} />
              <SavedFacts detail={detail} />
            </>
          ) : null}
        </div>
      ) : null}
      <ExplainPanel topic="downloads" />
    </Page>
  );
}
