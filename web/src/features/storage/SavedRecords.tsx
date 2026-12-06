/**
 * Saved records that have no row of their own under Stored items: knowledge practice
 * attempts, thinking runs, course progress, embedding corpora, MiniLM exports, ONNX comparisons and
 * older development reports, chat model exports, model trees and notes snapshots. Each group lists what is saved with the size measured now, what
 * still uses it, and deletes one through the lab's shared deletion question
 * (components/ConfirmDeletion, server/modellab/deletion_kinds.py).
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { formatBytes } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { storageKey } from "./queries";

/** One row of a deletable kind's catalogue (`GET /api/deletions/<kind>`). */
export type CatalogueRow = { id: string; name: string; bytes: number; used_by: string[]; draft?: boolean };

const GROUPS = [
  { kind: "practice-attempt", title: "Knowledge practice attempts", where: "/knowledge/practice", place: "Knowledge, Practice",
    what: "Each Find passages or Compare local answers in the knowledge practice saves one attempt, so it can be reopened without running a model." },
  { kind: "thinking-run", title: "Thinking runs", where: "/knowledge/thinking", place: "Knowledge, Thinking on and off",
    what: "Each run of a question with thinking on or off saves the exact request, the streamed reply and its timings." },
  { kind: "thinking-steps-run", title: "Worked-steps training runs", where: "/knowledge/thinking/steps", place: "Knowledge, Can a small model learn to show its working?",
    what: "Each finished run of the worked-steps exercise saves every model's held-back checks and what it wrote; the trained models themselves are not kept." },
  { kind: "learn-lookup-run", title: "Learn-or-look-up comparisons", where: "/knowledge/learn-or-look-up", place: "Knowledge, Learn or look up",
    what: "Each comparison saves every answer with its exact input, search ranking and check, and the trained models' sizes and digests. The models themselves were never saved." },
  { kind: "course-progress", title: "Course progress", where: "/courses", place: "Courses",
    what: "One record per course you have started: which steps are done, which answers wait for review and the step to continue from. Deleting it starts that course afresh; what the lessons made in the lab (datasets, tokenisers, runs) stays." },
  { kind: "embedding-corpus", title: "Embedding corpora", where: "/embeddings", place: "Embeddings",
    what: "Passages, questions and grades saved for training and testing an encoder, with any unsaved grading draft. A corpus a run trained on cannot be deleted while that run exists: the run's record points at it." },
  { kind: "minilm-file", title: "MiniLM exports, ONNX comparisons and older reports", where: "/embeddings", place: "Embeddings",
    what: "Files the MiniLM tools saved: inference exports, ONNX comparisons, and development reports a later rerun replaced, which no page can open any more." },
  { kind: "model-tree", title: "Model trees", where: "/model-tree", place: "Model tree",
    what: "Each tree holds its own copies of the base and the fine-tune, the adapter, the merged and averaged models and the quantised copies, as safetensors files, with their measurements. Deleting a tree leaves the fine-tune it was grown from." },
  { kind: "chat-export", title: "Chat model exports", where: "/train/chat-tuning", place: "Train, Fine-tune a chat model",
    what: "Each saved step's export: the two FP32 copies the merge command wrote, the GGUF files and receipts from the convert and check commands, and the Modelfile Import used. A model you imported into Ollama is Ollama's own copy: deleting the export leaves it there, and the lab never removes it. Remove it with ollama rm and its name." },
  { kind: "notes-snapshot", title: "Notes snapshots", where: "/datasets", place: "Datasets",
    what: "Each numbered snapshot of an imported notes export. Snapshots of one collection share the text of pages they hold in common, so deleting one removes only the text no other snapshot of that collection holds. A snapshot a dataset was made from cannot be deleted while that dataset exists: the dataset names it as its source. The collection keeps its numbering, so a later import never reuses a deleted snapshot's number." },
] as const;

/** "Embedding corpus …" read inside a sentence: "embedding corpus …"; a name such as "MiniLM" keeps its capitals. */
const sentenceStart = (name: string) => /^[A-Z][a-z]/.test(name) ? name[0]!.toLowerCase() + name.slice(1) : name;

function Group({ group, onDeleted }: { group: (typeof GROUPS)[number]; onDeleted: (words: string) => void }) {
  const client = useQueryClient();
  const rows = useQuery({ queryKey: ["storage", "records", group.kind],
    queryFn: ({ signal }) => api.get<CatalogueRow[]>(`/api/deletions/${group.kind}`, { signal }) });
  const total = rows.data?.reduce((sum, row) => sum + row.bytes, 0) ?? 0;
  return <section className="saved-records__group" aria-labelledby={`records-${group.kind}`}>
    <h3 id={`records-${group.kind}`}>{group.title}</h3>
    <p className="section__note">{group.what} Made on <Link to={group.where}>{group.place}</Link>.</p>
    {rows.isPending ? <Loading label={`Measuring ${group.title.toLowerCase()}`} /> : null}
    {rows.isError ? <ErrorState error={rows.error} retry={() => void rows.refetch()} /> : null}
    {rows.data?.length === 0 ? <p>None saved now.</p> : null}
    {rows.data && rows.data.length > 0 ? <>
      <p><span className="num">{rows.data.length}</span> saved, <span className="num">{formatBytes(total)}</span> measured now.</p>
      <ul className="saved-records__list">
        {rows.data.map(row => {
          const route = serverDeletion(group.kind, row.id);
          return <li key={row.id} className="saved-records__row">
            <p><strong>{row.name}</strong> · <span className="num">{formatBytes(row.bytes)}</span>{row.draft ? " · with an unsaved grading draft" : ""}</p>
            {row.used_by.length > 0 ? <p className="section__note">Used by {row.used_by.join(", ")}.</p> : null}
            <ConfirmDeletion level={4} label={`Delete: ${row.name}`} title={`Delete ${sentenceStart(row.name)}?`} load={route.load} confirm={route.confirm}
              onDeleted={(preview, result) => {
                void client.invalidateQueries({ queryKey: ["storage", "records", group.kind] });
                void client.invalidateQueries({ queryKey: storageKey, exact: true });
                const bytes = (result as { bytes?: number }).bytes ?? preview.bytes;
                onDeleted(`Deleted ${sentenceStart(row.name)}${typeof bytes === "number" ? ` (${formatBytes(bytes)})` : ""}.`);
              }} />
          </li>;
        })}
      </ul>
    </> : null}
  </section>;
}

export function SavedRecords() {
  const [deleted, setDeleted] = useState<string | null>(null);
  const doneLine = useRef<HTMLParagraphElement>(null);
  // A deleted row is gone: focus the line saying what went.
  useLayoutEffect(() => { if (deleted) doneLine.current?.focus(); }, [deleted]);
  return <section className="section storage-card saved-records" aria-labelledby="storage-records">
    <h2 className="section__title" id="storage-records">Other saved records</h2>
    <p className="section__note">These are kept in the lab's data folder and are not removed by themselves. Deleting one asks first and lists
      exactly what goes.</p>
    {deleted ? <p className="note" role="status" tabIndex={-1} ref={doneLine}>{deleted}</p> : null}
    {GROUPS.map(group => <Group key={group.kind} group={group} onDeleted={setDeleted} />)}
  </section>;
}
