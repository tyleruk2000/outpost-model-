import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { Download, DownloadHistory, DownloadLists } from "../../api/types";
import { formatBytes, formatDate } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { DownloadControls } from "./DownloadControls";
import { speedLabel, stateLabel, timeLeft } from "./format";

function DownloadRow({ download: d, onLeaveGroup }: { download: Download; onLeaveGroup: () => void }) {
  const finished = d.state === "completed" || d.state === "cancelled";
  const count = formatBytes(d.received_bytes);
  return <li>
    <div className="dl-row-top">
      <div><h3><Link to={`/downloads/${encodeURIComponent(d.id)}`}>{d.title || d.id}</Link></h3>
        <p className="dl-meta">{stateLabel(d.state)}{d.host && ` · ${d.host}`}{d.finished_at && ` · ${formatDate(d.finished_at)}`}</p></div>
      <DownloadControls download={d} onLeaveGroup={onLeaveGroup} />
    </div>
    {!finished && !d.damaged && <p className="dl-values">
      {d.total_bytes !== null && d.total_bytes > 0 && <progress aria-label={`Bytes received for ${d.title}`} value={d.received_bytes} max={d.total_bytes} />}
      <span>{d.total_bytes === null ? `${count} received · total unknown` : `${count} of ${formatBytes(d.total_bytes)}`}</span>
      {d.bytes_per_second !== null && <span>{speedLabel(d.bytes_per_second)}</span>}
      {d.eta_seconds !== null && <span>about {timeLeft(d.eta_seconds)} left</span>}
    </p>}
    {d.location_name && <p className="dl-meta">{d.location_name}{d.location_connected === false ? " · disconnected" : ""}</p>}
    {d.message && <p className="dl-meta">{d.message}</p>}
    {d.error && <p className="dl-problem">{d.error.message}{d.error.hint && ` ${d.error.hint}`}</p>}
  </li>;
}

function Rows({ downloads, empty, onLeaveGroup }: { downloads: Download[]; empty: string; onLeaveGroup: () => void }) {
  return downloads.length ? <ul className="dl-rows">{downloads.map((d) => <DownloadRow key={d.id} download={d} onLeaveGroup={onLeaveGroup} />)}</ul> : <p className="dl-meta">{empty}</p>;
}

function SetAsideRow({ item, onRemoved }: { item: DownloadLists["set_aside"][number]; onRemoved: () => void }) {
  const [confirm, setConfirm] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  // Keeping the record returns focus to the removal button once it is drawn enabled again and
  // the question has gone, not on the next frame, which on a slow machine need not come after.
  const focusAfterKeep = useRef(false);
  useEffect(() => {
    if (!focusAfterKeep.current || confirm) return;
    focusAfterKeep.current = false;
    trigger.current?.focus();
  });
  const client = useQueryClient();
  const remove = useMutation({
    mutationFn: () => api.delete(`/api/downloads/set-aside/${encodeURIComponent(item.id)}`),
    onSuccess: () => {
      onRemoved();
      void client.invalidateQueries({ queryKey: ["downloads", "list"] });
    },
  });
  return <li><h3 className="num">{item.id}</h3><p>{item.reason}</p>
    <button type="button" className="button" ref={trigger} data-no-explain="disclosure" disabled={confirm} onClick={() => setConfirm(true)}>Remove set-aside record</button>
    {confirm && <div className="dl-confirm confirm-block" role="group" aria-label={`Remove ${item.id}?`}>
      <p>This removes the set-aside record and its download folder, including any partial file.</p>
      <div className="dl-actions">
        <button type="button" autoFocus data-no-explain="disclosure" className="button" disabled={remove.isPending} onClick={() => {
          focusAfterKeep.current = true;
          setConfirm(false);
        }}>Keep record</button>
        <Explained action="downloads.set_aside.remove">
          {control => <button type="button" className="button" {...control} disabled={remove.isPending} onClick={() => remove.mutate()}>Confirm removal</button>}
        </Explained>
      </div>
    </div>}
    {remove.isError && <ErrorState error={remove.error} />}
  </li>;
}

function History({ lists }: { lists: DownloadLists }) {
  const heading = useRef<HTMLHeadingElement>(null);
  const [askedOffset, setOffset] = useState(0);
  const size = 20;
  const lastOffset = Math.max(0, Math.floor((lists.history_total - 1) / size) * size);
  const offset = Math.min(lastOffset, askedOffset);
  const query = useQuery({
    queryKey: ["downloads", "history", offset],
    queryFn: ({ signal }) => api.get<DownloadHistory>(`/api/downloads/history?offset=${offset}&limit=${size}`, { signal }),
    enabled: offset > 0,
  });
  const downloads = offset === 0 ? lists.history : query.data?.downloads;
  const total = offset === 0 ? lists.history_total : query.data?.total ?? lists.history_total;
  return <section className="dl-section" aria-labelledby="download-history"><h2 id="download-history" tabIndex={-1} ref={heading}>History</h2>
    {offset > 0 && query.isPending && <Loading label="Loading older downloads" />}
    {offset > 0 && query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {downloads && <Rows downloads={downloads} empty="No completed or cancelled downloads." onLeaveGroup={() => heading.current?.focus()} />}
    {(offset > 0 || total > size) && <div className="dl-actions">
      <button type="button" className="button" data-no-explain="paging" disabled={offset === 0} onClick={() => setOffset(offset - size)}>Newer downloads</button>
      {downloads && downloads.length > 0 && <span className="num">{offset + 1}–{offset + downloads.length} of {total}</span>}
      <button type="button" className="button" data-no-explain="paging" disabled={offset + size >= total} onClick={() => setOffset(offset + size)}>Older downloads</button>
    </div>}
  </section>;
}

export function DownloadGroups({ lists }: { lists: DownloadLists }) {
  const progressHeading = useRef<HTMLHeadingElement>(null);
  const attentionHeading = useRef<HTMLHeadingElement>(null);
  return <>
    <section className="dl-section" aria-labelledby="downloads-in-progress">
      <h2 id="downloads-in-progress" tabIndex={-1} ref={progressHeading}>In progress</h2>
      {lists.in_progress.length > 0 && <p className="dl-meta">Each row follows one file from its source to the lab. A filled bar shows received bytes out of the expected size. The status tells you whether the file still has checks to finish.</p>}
      <Rows downloads={lists.in_progress} empty="No dataset file is downloading or waiting to download." onLeaveGroup={() => progressHeading.current?.focus()} />
      {lists.in_progress.length === 0 && <p className="dl-meta">Uploaded or pasted text and the built-in sample never use this queue. A file joins this queue only
        when a dataset needs a file larger than the 50 MB the lab fetches in one go, or whose size its server does not
        state, from a web address, a public text or Hugging Face, and you confirm it; or when you send any file from those to a
        storage location other than the lab data folder; or when you start a Hugging Face split's files under Download a
        Hugging Face dataset on this page. Start one from <Link to="/datasets">Datasets</Link> with New dataset, or plan
        a Hub split here. The recorder’s model download and its Prepare connect out without this queue; they show
        under Tasks while they run.</p>}
    </section>
    <section className="dl-section" aria-labelledby="download-attention">
      <h2 id="download-attention" tabIndex={-1} ref={attentionHeading}>Needs attention</h2>
      <Rows downloads={lists.needs_attention} empty={lists.set_aside.length ? "The lab set these records aside when it read the downloads folder." : "No downloads need attention."} onLeaveGroup={() => attentionHeading.current?.focus()} />
      {lists.set_aside.length > 0 && <>
        <h3>Set-aside records</h3>
        <ul className="dl-rows">{lists.set_aside.map((item) => <SetAsideRow key={item.id} item={item} onRemoved={() => attentionHeading.current?.focus()} />)}</ul>
      </>}
    </section>
    <History lists={lists} />
  </>;
}
