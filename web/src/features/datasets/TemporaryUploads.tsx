import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { formatBytes, formatDate } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";

/** One upload waiting in the data folder (server/modellab/deletion_kinds.py _upload_catalogue). */
export type TemporaryUpload = {
  id: string; name: string; bytes: number; created_at: string; last_used_at: string; keep_hours: number; in_use: string | null;
};

export const temporaryUploadsKey = ["datasets", "temporary-uploads"] as const;

/** Describes the existing startup policy; opening this view never cleans uploads. With
 * `list`, it can also list the uploads waiting now, each deletable after a preview. */
export function TemporaryUploads({ diagram = false, list = false }: { diagram?: boolean; list?: boolean }) {
  return <div className="section__note">
    {diagram && <LearningFlow label="From your file to a saved dataset" steps={[
      { label: "Your original", detail: "The file stays on your device.", why: "Keep it so you can import again.", visual: "text" },
      { label: "Temporary upload", detail: "A copy waits on the lab computer.", why: "The dataset builder needs a local source to read.", visual: "save" },
      { label: "Saved dataset", detail: "Make dataset prepares and saves its text.", why: "Tokenisers and training can reuse the prepared records.", visual: "split" },
    ]} />}
    <p><strong>Uploads are temporary.</strong> When the lab starts, it removes completed uploads with
      more than 24 hours since their last use, and clears unfinished transfers.
      Using an upload as a source or opening its ZIP preview refreshes that time.
      Viewing Storage or saved dataset records does not.
      A finished dataset keeps its own saved copies. Keep your original files for re-importing an unfinished draft.</p>
    {list ? <WaitingUploads /> : null}
  </div>;
}

/** The uploads waiting now. Removing a file from the form above does not delete its
 * upload, so the copy stays here until it is deleted or the 24-hour rule clears it. */
function WaitingUploads() {
  const [open, setOpen] = useState(false);
  const [deleted, setDeleted] = useState<string | null>(null);
  const doneLine = useRef<HTMLParagraphElement>(null);
  const client = useQueryClient();
  const uploads = useQuery({ queryKey: temporaryUploadsKey, enabled: open,
    queryFn: ({ signal }) => api.get<TemporaryUpload[]>("/api/deletions/upload", { signal }) });
  useLayoutEffect(() => { if (deleted) doneLine.current?.focus(); }, [deleted]);
  const total = uploads.data?.reduce((sum, row) => sum + row.bytes, 0) ?? 0;
  return <details className="temporary-uploads" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Temporary uploads on this computer</summary>
    <div className="temporary-uploads__body">
    <p>Removing a file from this form does not delete its upload: the copy waits in the lab's data folder until you delete it here,
      or until the lab starts more than 24 hours after its last use.</p>
    {deleted ? <p role="status" tabIndex={-1} ref={doneLine}>{deleted}</p> : null}
    {open && uploads.isPending ? <Loading label="Listing the temporary uploads" /> : null}
    {uploads.isError ? <ErrorState error={uploads.error} retry={() => void uploads.refetch()} /> : null}
    {uploads.data?.length === 0 ? <Empty title="No temporary uploads" hint="A file you choose above is copied here while you build the dataset." /> : null}
    {uploads.data && uploads.data.length > 0 ? <>
      <p>{uploads.data.length} {uploads.data.length === 1 ? "upload takes" : "uploads take"} {formatBytes(total)}, measured now.</p>
      <ul className="temporary-uploads__list">
        {uploads.data.map(row => {
          const route = serverDeletion("upload", row.id);
          return <li key={row.id} className="temporary-uploads__item">
            <p><strong>{row.name}</strong> · {formatBytes(row.bytes)} · last used {formatDate(row.last_used_at)}</p>
            <ConfirmDeletion level={4} label={`Delete the upload ${row.name}`} title={`Delete the temporary upload “${row.name}”?`}
              load={route.load} confirm={route.confirm}
              unavailable={row.in_use ? `${row.in_use}, so it cannot be deleted now.` : null}
              describe={() => <p>This deletes the lab's copy of the file, and the short description file the lab keeps beside it (so the list counts
                two files). Your original file is not touched, and a dataset already made from it keeps its own copy. A dataset draft that still
                lists this upload will be refused when you make it.</p>}
              onDeleted={(_, result) => {
                void client.invalidateQueries({ queryKey: temporaryUploadsKey });
                void client.invalidateQueries({ queryKey: ["storage"] });
                const bytes = (result as { bytes?: number }).bytes;
                setDeleted(`Deleted the temporary upload “${row.name}”${typeof bytes === "number" ? ` (${formatBytes(bytes)})` : ""}.`);
              }} />
          </li>;
        })}
      </ul>
    </> : null}
    </div>
  </details>;
}
