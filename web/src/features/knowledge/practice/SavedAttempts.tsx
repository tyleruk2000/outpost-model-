/**
 * The practice attempts saved on this computer, with a way to delete each one.
 *
 * Every "Find passages" and "Compare local answers" saves an attempt as one file in
 * the lab's data folder (`knowledge_bases/practice/<id>.json`). Nothing removes them
 * by itself; here each can be opened again or deleted with the lab's shared deletion
 * question (preview, then confirm). The list is read only when the person opens it.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../../api/client";
import { ConfirmDeletion, serverDeletion } from "../../../components/ConfirmDeletion";
import { formatBytes, formatDate } from "../../../components/format";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";

export const practiceEndpoint = "/api/knowledge/practice";

/** One saved attempt (knowledge/practice_routes.py saved_attempts). */
export type SavedAttempt = {
  id: string; kind: "search" | "answers" | null; case_id: string | null; question: string | null;
  created_at: string | null; bytes: number | null; damaged: boolean;
};

const KIND_WORDS = { search: "Passages found", answers: "Passages and local answers" } as const;

export function attemptWords(row: SavedAttempt): string {
  if (row.damaged || !row.kind) return "A saved attempt that can no longer be read";
  return `${KIND_WORDS[row.kind]}${row.created_at ? `, ${formatDate(row.created_at)}` : ""}`;
}

/** Delete one saved attempt: the shared preview, then confirmation. */
export function DeleteAttempt({ row, onDeleted }: { row: SavedAttempt; onDeleted: (words: string) => void }) {
  const client = useQueryClient();
  const route = serverDeletion("practice-attempt", row.id);
  return <ConfirmDeletion level={4} label={`Delete: ${attemptWords(row)}`} title="Delete this practice attempt?"
    load={route.load} confirm={route.confirm}
    describe={() => <p>This deletes the saved ranks{row.kind === "answers" ? " and the local model's replies" : ""} of this attempt. The practice
      questions, the recorded example and your other attempts stay.</p>}
    onDeleted={(_, result) => {
      client.removeQueries({ queryKey: [practiceEndpoint, "saved", row.id] });
      void client.invalidateQueries({ queryKey: [practiceEndpoint, "saved-list"] });
      const bytes = (result as { bytes?: number }).bytes;
      onDeleted(`Deleted the practice attempt “${attemptWords(row)}”${typeof bytes === "number" ? ` (${formatBytes(bytes)})` : ""}.`);
    }} />;
}

export function SavedAttempts() {
  const [open, setOpen] = useState(false);
  const [deleted, setDeleted] = useState<string | null>(null);
  const doneLine = useRef<HTMLParagraphElement>(null);
  const list = useQuery({ queryKey: [practiceEndpoint, "saved-list"], enabled: open,
    queryFn: ({ signal }) => api.get<SavedAttempt[]>(practiceEndpoint + "/saved", { signal }) });
  // The row that held the focus is gone after a deletion: focus the line saying what went.
  useLayoutEffect(() => { if (deleted) doneLine.current?.focus(); }, [deleted]);
  const total = list.data?.reduce((sum, row) => sum + (row.bytes ?? 0), 0) ?? 0;
  return <details className="kb-details" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Saved attempts on this computer</summary>
    <div className="kb-stack">
      <p>Each time you press Find passages or Compare local answers, the lab saves that attempt as one file in its data folder, so it can be
        opened again without running a model. Nothing deletes them for you.</p>
      {deleted ? <p role="status" tabIndex={-1} ref={doneLine}>{deleted}</p> : null}
      {open && list.isPending ? <Loading label="Listing the saved attempts" /> : null}
      {list.isError ? <ErrorState error={list.error} retry={() => void list.refetch()} /> : null}
      {list.data && list.data.length === 0 ? <Empty title="No saved attempts" hint="Find passages saves the first one." /> : null}
      {list.data && list.data.length > 0 ? <>
        <p>{list.data.length} {list.data.length === 1 ? "attempt takes" : "attempts take"} {formatBytes(total)}, measured now.</p>
        <ul className="kb-saved-attempts">
          {list.data.map(row => <li key={row.id} className="kb-saved-attempt">
            <p><strong>{attemptWords(row)}</strong>{row.bytes != null ? <> · {formatBytes(row.bytes)}</> : null}</p>
            {row.question ? <p>{row.question}</p> : null}
            {!row.damaged ? <Link to={"/knowledge/practice/saved/" + row.id}>Open this attempt</Link> : null}
            <DeleteAttempt row={row} onDeleted={setDeleted} />
          </li>)}
        </ul>
      </> : null}
    </div>
  </details>;
}
