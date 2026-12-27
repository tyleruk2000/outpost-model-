import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import { api, ApiError } from "../../api/client";
import type { RunInfo, StorageItem, StorageProgress } from "../../api/types";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { formatBytes } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { isActive, trainedOnName } from "../../api/runQueries";
import { storageKey } from "./queries";
import { RetentionPreview } from "./RetentionPreview";

const folders = { run: "runs", tokeniser: "tokenisers", dataset: "datasets", upload: "uploads" };
const names = { run: "Run", tokeniser: "Tokeniser", dataset: "Dataset", upload: "Upload" };

function Transfer({ reading }: { reading: StorageProgress }) {
  if (reading.status === "failed" && reading.error) {
    return <ErrorState error={new ApiError({ status: 0, ...reading.error })} />;
  }
  if (reading.status === "done") return <p role="status">{reading.action === "archive" ? "Archive complete." : "Restore complete."}</p>;
  const label = reading.action === "archive" ? "Archiving" : "Restoring";
  // The server first reserves the run, before it has counted the files to copy.
  if (reading.total === 0) return <div className="storage-progress">
    <span>{label} · preparing the transfer</span>
    <progress aria-label={label} />
  </div>;
  return <div className="storage-progress">
    <span>{label} · <span className="num">{formatBytes(reading.done)} of {formatBytes(reading.total)}</span> copied</span>
    <progress aria-label="Bytes copied" aria-valuetext={formatBytes(reading.done) + " of " + formatBytes(reading.total)}
      value={reading.done} max={reading.total} />
    {reading.done === reading.total && <span>All counted bytes have been copied. The lab is checking the transfer before marking it complete.</span>}
  </div>;
}

/** What Archive would copy out of the data folder for a private run, from the server's report. */
function ArchivePrivacy({ item }: { item: StorageItem }) {
  if (item.private === false || item.private === undefined) return null;
  const where = " Archive asks no question before copying them, so choose an archive folder that is not on a synced or shared drive.";
  if (item.private === null) return <p className="section__note">The lab cannot read whether this run's input was private. If it was, its saved steps carry that text to the archive folder.{where}</p>;
  return <p className="section__note">{item.saved_steps_hold_text
    ? "This run is private: its saved steps contain a copy of its private text."
    : "This run was trained on private text, and its saved weights may repeat parts of it."}{where}</p>;
}

interface Props {
  item: StorageItem;
  run: RunInfo | undefined;
  connected: boolean;
  reading: StorageProgress | undefined;
  onDeleted: (name: string) => void;
}

export function StorageItemRow(props: Props) {
  const { item } = props;
  if (item.type === "knowledge") return <li className="storage-item">
    <div className="storage-item__head">
      <div><h3><Link to="/knowledge#saved-evidence">{item.name}</Link></h3>
        <p className="section__note">Snapshots, searches and answer comparisons. Practice attempts, thinking runs, worked-steps runs and learn-or-look-up comparisons are counted under Other saved records, below. Review dependent copies in the knowledge-base lab before deletion.</p></div>
      <span className="storage-item__size num">{item.bytes === null ? "Size unknown" : formatBytes(item.bytes)}</span>
    </div>
    {item.error && <ErrorState error={new ApiError({ status: 0, ...item.error })} />}
  </li>;
  if (item.type === "outpost_chat") return <li className="storage-item">
    <div className="storage-item__head">
      <div><h3><Link to="/recorder?view=compare">{item.name}</Link></h3>
        <p className="section__note">Copies of recorded Outpost requests, which can hold passages from private documents, and the replies to them. Delete a
          case set or a comparison on the Compare models screen.</p></div>
      <span className="storage-item__size num">{item.bytes === null ? "Size unknown" : formatBytes(item.bytes)}</span>
    </div>
  </li>;
  if (item.type === "agents") return <li className="storage-item">
    <div className="storage-item__head">
      <div><h3><Link to="/agents/workflows">{item.name}</Link></h3>
        <p className="section__note">Every agents lab run: its record, the exact requests and replies, for a durable steps run its journal and
          notes files, and for a browser run the shop’s saved state. To delete one run, open it in the agents lab (Show beside it) and choose
          Delete this run; a data reset removes them all.</p>
        <p className="section__note">It also holds the gateway’s request log, kept bytes, cache and experiments, and its settings
          {item.gateway_bytes == null ? "" : `, of which the gateway’s files take ${formatBytes(item.gateway_bytes)}`}. Delete the gateway’s records, on
          the Agents lab’s tab <Link to="/agents/gateway">A gateway</Link>, removes all but its settings.</p></div>
      <span className="storage-item__size num">{item.bytes === null ? "Size unknown" : formatBytes(item.bytes)}</span>
    </div>
  </li>;
  return <StoredItem {...props} type={item.type} />;
}

/** A stored item whose deletion goes through the shared preview and confirmation
 * (server: its kind in `deletion_kinds.py`): what goes, measured now, and what still uses it. */
const sharedKeeps = {
  tokeniser: <p>The dataset it was fitted on is kept. A saved n-gram model keeps its own copy of the tokeniser.</p>,
  dataset: <p>Original source documents, in the folders it was read from, are kept.</p>,
  upload: <p>A dataset already made from it keeps its own copy of the text.</p>,
};

function SharedDeletion({ item, kind, unavailable, onDeleted }: { item: StorageItem; kind: "tokeniser" | "dataset" | "upload"; unavailable: string | null; onDeleted: () => void }) {
  const route = serverDeletion(kind, item.id);
  return <ConfirmDeletion level={4} title={kind === "upload" ? "Delete this temporary upload?" : `Delete this ${kind}?`} load={route.load} confirm={route.confirm} unavailable={unavailable}
    describe={kind === "dataset" ? () => <p>Its lab-owned token files and downloaded payloads on named locations go too.</p> : undefined}
    keeps={sharedKeeps[kind]} onDeleted={onDeleted} />;
}

/** A run's deletion: the shared preview and confirmation (server: kind `run` in
 * `deletion_run_kinds.py`) with Storage's own buttons, since a run's deletion also reaches
 * outside the data folder (the archive copy, a named location), which the preview names. */
function RunDeletion({ item, unavailable, onDeleted, onOpenChange }: { item: StorageItem; unavailable: boolean; onDeleted: () => void;
  onOpenChange: (open: boolean) => void }) {
  const route = serverDeletion("run", item.id);
  return <ConfirmDeletion level={4} title={`Delete ${item.name} ${item.id}?`} load={route.load} confirm={route.confirm} onOpenChange={onOpenChange}
    describe={() => <p>The run's folder goes with its metrics, samples and saved steps.</p>}
    keeps={<p>The dataset and tokeniser it trained with are kept.</p>}
    opener={(open, busy) => <Explained action="storage.item.ask_delete">
      {control => <button {...control} className="button button--small" type="button" disabled={busy || unavailable} onClick={open}>Delete</button>}
    </Explained>}
    deleteButton={(remove, disabled, pending) => <Explained action="storage.item.delete">
      {control => <button {...control} className="button button--small" type="button" disabled={disabled || unavailable} onClick={remove}>
        {pending ? "Deleting…" : "Confirm deletion"}</button>}
    </Explained>}
    onDeleted={onDeleted} />;
}

function StoredItem({ item, type, run, connected, reading, onDeleted }: Props & { type: keyof typeof folders }) {
  const client = useQueryClient();
  const titleId = useId();
  const askingId = useId();
  // While the run's deletion question is open, Archive and Restore wait: a transfer started
  // under it would only make the listing stale, and its confirmation refused.
  const [asking, setAsking] = useState(false);
  const path = "/api/" + folders[type] + "/" + encodeURIComponent(item.id);
  const change = useMutation({
    mutationFn: (action: "archive" | "restore") => api.post<StorageProgress>(path + "/" + action),
    // Even a tiny copy can finish before its POST returns. Read the latest committed state.
    onSuccess: async () => { await client.invalidateQueries({ queryKey: storageKey }); },
  });
  const isRun = item.type === "run";
  const active = run && isActive(run);
  const busy = change.isPending || reading?.status === "running";
  const missingArchive = item.archived === true && (!connected || run?.archive_connected === false);
  const unavailable = Boolean(item.error) || (isRun && (!run || active || missingArchive || run.checkpoint_location_connected === false));
  const blocked = busy || unavailable;
  const archivedBytes = item.archived_bytes ?? 0;
  const trainedOn = run?.config ? trainedOnName(run.config) : null;

  return <li className="storage-item"><div role="group" aria-labelledby={titleId}>
    <div className="storage-item__head">
      <div>
        <h3 id={titleId}>{isRun && !item.error ? <Link to={"/runs/" + encodeURIComponent(item.id)}>{item.name}</Link> : item.name}</h3>
        <p className="section__note">{names[type]}{item.name !== item.id && <> · <code>{item.id}</code></>}
          {trainedOn && <> · trained on {trainedOn}</>}
          {typeof item.received_from === "string" && <> · <span className="storage-item__received">Received from {item.received_from || "a control lab"}</span></>}
          {item.archived && " · Archived"}
          {run?.checkpoint_location_connected != null && <> · Saved weights on {String(run.config.checkpoint_location_name ?? "the chosen location")} ({run.checkpoint_location_connected ? "connected" : "disconnected"})</>}</p>
      </div>
      <div className="storage-item__size">
        <span className="num">{item.bytes === null ? "Size unknown" : formatBytes(item.bytes)}</span>
        {item.archived && item.bytes !== null && <p>{formatBytes(item.bytes - archivedBytes)} local · {formatBytes(archivedBytes)} in archive (last recorded)</p>}
      </div>
    </div>
    {isRun && !item.error && <p><Link to={"/runs/" + encodeURIComponent(item.id) + "#where-the-time-goes"}>Where the time goes</Link></p>}
    <div className="storage-actions">
      {isRun && run?.checkpoint_location_connected == null && (item.archived
        ? <Explained action="storage.item.restore">
          {control => <button className="button button--small" type="button" {...control} disabled={unavailable || !connected || asking} aria-disabled={busy || undefined}
            aria-describedby={asking ? `${control["aria-describedby"]} ${askingId}` : control["aria-describedby"]}
            onClick={() => { if (!busy) change.mutate("restore"); }}>Restore</button>}
        </Explained>
        : <Explained action="storage.item.archive">
          {control => <button className="button button--small" type="button" {...control} disabled={unavailable || !connected || asking} aria-disabled={busy || undefined}
            aria-describedby={asking ? `${control["aria-describedby"]} ${askingId}` : control["aria-describedby"]}
            onClick={() => { if (!busy) change.mutate("archive"); }}>Archive</button>}
        </Explained>)}
      {type === "tokeniser" || type === "dataset" || type === "upload" ? <SharedDeletion item={item} kind={type} unavailable={item.error ? "Its record could not be read; see the error below." : blocked ? "Wait for the work on it to finish." : null}
        onDeleted={() => { onDeleted(item.name); void client.invalidateQueries({ queryKey: [folders[type]] }); void client.invalidateQueries({ queryKey: storageKey }); }} />
        : <RunDeletion item={item} unavailable={blocked} onOpenChange={setAsking}
          onDeleted={() => { onDeleted(item.name); void client.invalidateQueries({ queryKey: ["runs"] }); void client.invalidateQueries({ queryKey: storageKey }); }} />}
    </div>
    {item.error && <ErrorState error={new ApiError({ status: 0, ...item.error })} />}
    {asking && isRun && run?.checkpoint_location_connected == null && <p className="section__note" id={askingId}>
      {item.archived ? "Restore" : "Archive"} waits while the deletion question is open.</p>}
    {missingArchive && <p className="section__note">Connect the archive containing this run to restore or delete it.</p>}
    {active && <p className="section__note">Stop this run before archiving or deleting it.</p>}
    {isRun && !item.error && !item.archived && <ArchivePrivacy item={item} />}
    {reading && !item.error && <Transfer reading={reading} />}
    {isRun && !item.error && <RetentionPreview runId={item.id} runStatus={run?.status}
      placementVersion={JSON.stringify([item.archived, connected, run?.checkpoint_location_connected, run?.status,
        run?.step, reading?.status])} />}
    {change.isError && <ErrorState error={change.error} />}
  </div></li>;
}
