import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { formatBytes } from "../../components/format";
import { ErrorState } from "../../components/StateViews";
import type { LocationInfo } from "./locations";

/** What the lab keeps in its own folder on a location (locations._owned_preview). */
export type OwnedPreview = {
  id: string; name: string; folder: string; exists: boolean; files: number; bytes: number;
  collections: { name: string; files: number; bytes: number }[]; users: string[];
};

const COLLECTION_WORDS: Record<string, string> = {
  tokens: "token files (the numbered text training reads)",
  runs: "saved weights (checkpoints and snapshots)",
  downloads: "downloaded files",
};

/** Preview, then remove, the folder the lab made on a registered location. The preview
 * says exactly what would go and what still uses it; removal sends back the totals the
 * person saw, and the server refuses if the folder changed since. */
export function OwnedFolder({ location }: { location: LocationInfo }) {
  const [preview, setPreview] = useState<OwnedPreview>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [removed, setRemoved] = useState<string>();
  const shown = useRef<HTMLDivElement>(null);
  const headingId = useId();
  const client = useQueryClient();
  useEffect(() => { if (preview || removed) { shown.current?.scrollIntoView?.({ block: "nearest" }); shown.current?.focus(); } }, [preview, removed]);

  async function look() {
    setBusy(true); setError(undefined); setRemoved(undefined);
    try { setPreview(await api.get<OwnedPreview>(`/api/storage/locations/${location.id}/owned`)); }
    catch (cause) { setError(cause); } finally { setBusy(false); }
  }
  async function remove() {
    if (!preview) return;
    setBusy(true); setError(undefined);
    try {
      const done = await api.post<{ files: number; bytes: number }>(`/api/storage/locations/${location.id}/owned/remove`,
        { files: preview.files, bytes: preview.bytes });
      setPreview(undefined);
      setRemoved(`Removed ${done.files.toLocaleString("en-GB")} files (${formatBytes(done.bytes)}) in the lab folder on ${location.name}. ${location.name} is still registered.`);
      void client.invalidateQueries({ queryKey: ["storage"] });
    } catch (cause) { setError(cause); } finally { setBusy(false); }
  }

  return <div className="owned-folder">
    <Explained action="storage.locations.owned_preview">
      {control => <button {...control} type="button" className="button button--small" disabled={!location.connected || busy}
        onClick={() => void look()}>{`Preview removal of the lab folder on ${location.name}`}</button>}
    </Explained>
    {error != null && <ErrorState error={error} />}
    {removed && <div ref={shown} tabIndex={-1}><p role="status">{removed}</p></div>}
    {preview && <div ref={shown} tabIndex={-1} className="owned-folder__preview" role="region" aria-labelledby={headingId}>
      <h4 id={headingId}>The lab folder on {location.name}</h4>
      {!preview.exists ? <p>The lab has not written anything here yet: there is no <code>{preview.folder}</code>. Nothing to remove.</p> : <>
        <p>Only this folder would be deleted: <code>{preview.folder}</code>. It holds{" "}
          <span className="num">{preview.files.toLocaleString("en-GB")}</span> files, <span className="num">{formatBytes(preview.bytes)}</span>.
          Everything else in <code>{location.path}</code> is left as it is and was not read.</p>
        <table className="data-table"><caption>What is in the lab folder, measured now</caption>
          <thead><tr><th scope="col">Kind</th><th scope="col" className="data-table__num">Files</th><th scope="col" className="data-table__num">Size</th></tr></thead>
          <tbody>{preview.collections.map(item => <tr key={item.name}>
            <th scope="row">{COLLECTION_WORDS[item.name] ?? item.name}</th>
            <td className="data-table__num">{item.files.toLocaleString("en-GB")}</td><td className="data-table__num">{formatBytes(item.bytes)}</td></tr>)}</tbody>
        </table>
        {preview.users.length > 0
          ? <p role="status">Still used by {preview.users.join(", ")}. Delete those first; until then the folder cannot be removed, because they would lose their files.</p>
          : <p>No saved run or dataset uses this location now.</p>}
        <Explained action="storage.locations.owned_remove">
          {control => <button {...control} type="button" className="button button--small" disabled={busy || preview.users.length > 0}
            onClick={() => void remove()}>{`Remove the lab folder on ${location.name}`}</button>}
        </Explained>
      </>}
    </div>}
  </div>;
}
