/**
 * Saved records that have no row of their own under Stored items: knowledge practice
 * attempts, thinking runs, agent safety experiments and runs, course progress, embedding corpora, MiniLM exports, ONNX comparisons and
 * older development reports, chat model exports, exports for Workers AI, model trees, speed, size and quality benches, Inside a reply measurements, saved patching maps, GPT-2 and Qwen copies, the Hub lesson's downloads, own example sets, their preparations,
 * own-examples training runs, notes snapshots, recorder captures, Outpost case sets and comparisons, and knowledge-base snapshots, searches and answer attempts. Each group lists what is saved with the size measured now, what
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
export type CatalogueRow = { id: string; name: string; bytes: number; used_by: string[]; draft?: boolean; note?: string };

const GROUPS = [
  { kind: "practice-attempt", title: "Knowledge practice attempts", where: "/knowledge/practice", place: "Knowledge, Practice",
    what: "Each Find passages or Compare local answers in the knowledge practice saves one attempt, so it can be reopened without running a model." },
  { kind: "thinking-run", title: "Thinking runs", where: "/knowledge/thinking", place: "Knowledge, Thinking on and off",
    what: "Each run of a question with thinking on or off saves the exact request, the streamed reply and its timings." },
  { kind: "thinking-steps-run", title: "Worked-steps training runs", where: "/knowledge/thinking/steps", place: "Knowledge, Can a small model learn to show its working?",
    what: "Each finished run of the worked-steps exercise saves every model's held-back checks and what it wrote; the trained models themselves are not kept." },
  { kind: "learn-lookup-run", title: "Learn-or-look-up comparisons", where: "/knowledge/learn-or-look-up", place: "Knowledge, Learn or look up",
    what: "Each comparison saves every answer with its exact input, search ranking and check, and the trained models' sizes and digests. The models themselves were never saved." },
  { kind: "agent-safety", title: "Agent safety experiments and runs", where: "/agents/safety", place: "Agents lab, When text gives orders",
    what: "Each safety experiment keeps every run with its exact model requests and replies, its practice outbox and the judge's verdict; each single run is kept the same way. The practice messages are lines in these records and were never sent anywhere. Nothing is deleted while it is running." },
  { kind: "course-progress", title: "Course progress", where: "/courses", place: "Courses",
    what: "One record per course you have started: which steps are done, which answers wait for review and the step to continue from. Deleting it starts that course afresh; what the lessons made in the lab (datasets, tokenisers, runs) stays." },
  { kind: "embedding-corpus", title: "Embedding corpora", where: "/embeddings", place: "Embeddings",
    what: "Passages, questions and grades saved for training and testing an encoder, with any unsaved grading draft. A corpus a run trained on cannot be deleted while that run exists: the run's record points at it." },
  { kind: "minilm-file", title: "MiniLM exports, ONNX comparisons and older reports", where: "/embeddings", place: "Embeddings",
    what: "Files the MiniLM tools saved: inference exports, ONNX comparisons, and development reports a later rerun replaced, which no page can open any more." },
  { kind: "model-tree", title: "Model trees", where: "/model-tree", place: "Model tree",
    what: "Each tree holds its own copies of the base and the fine-tune, the adapter, the merged and averaged models and the quantised copies, as safetensors files, with their measurements. Deleting a tree leaves the fine-tune it was grown from." },
  { kind: "edge-bench", title: "Speed, size and quality benches", where: "/edge", place: "Speed, size and quality",
    what: "Each bench holds its own copies of one saved GPT step in up to six number formats, as files, and its bench.json with every measurement. Deleting a bench leaves the runs it measured. An unfinished bench is the folder a lab stopped while making one left behind. Nothing here is deleted while a bench is running." },
  { kind: "inference-record", title: "Inside a reply measurements", where: "/inference", place: "Inside a reply",
    what: "Each measured section keeps one record: its settings, the prompt's token ids, every timing with the load average beside it, and the replies it wrote. It holds no copy of the model. Deleting one leaves the run it measured; deleting a run deletes its records too. An unfinished record is the folder a lab stopped while measuring left behind. Nothing here is deleted while a section is being measured." },
  { kind: "intervention-map", title: "Saved patching maps", where: "/intervene", place: "Swap one activation",
    what: "Each saved map is one JSON record: the pair of prompts, its checks, the clean and corrupted margins and every patched run's raw margin. It holds no weights; deleting it leaves the run it was made from." },
  { kind: "evaluation", title: "Evaluation sets and saved replies", where: "/evaluation", place: "Evaluation lab",
    what: "Each set holds its cases, its prompts, every scoring and judge run made on it and its own count of looks at its held-out cases; deleting the set deletes those runs and the saved replies only its runs name. The lab-wide count of looks at each held-out case, which follows its question across sets, is kept: the same cases in another set, or in a set made again after every set is deleted, carry their count; only resetting the lab’s data removes it. The saved replies of one set, or all of them, can be deleted alone: a run then sends those calls again. Nothing is deleted while an evaluation run is going." },
  { kind: "distil-set", title: "Synthetic sets", where: "/distil", place: "Teach a small model",
    what: "Each set holds its plan, the teacher’s replies and labels, its cleaning funnel and its kept lines. A student trained on a set is listed with it and deleted with it. A dataset saved from a set keeps its own copy of the lines and is not touched. Nothing is deleted while the set is being written." },
  { kind: "distil-student", title: "Distilled students", where: "/distil", place: "Teach a small model",
    what: "Each student holds a copy of the lines it was trained on, its weights, its scores and its reads of the test split. The lab-wide count of reads of the test split is kept when a student is deleted; only resetting the lab’s data removes it. Nothing is deleted while the student is training or being scored." },
  { kind: "narrow-run", title: "Narrow-model runs", where: "/narrow", place: "A narrow model for a search box",
    what: "Each run holds its settings, the weights of each trained seed, its curves, its development scores and its reads of the authored test. The lab-wide count of looks at each authored item is kept when a run is deleted; only resetting the lab’s data removes it. Nothing is deleted while the run is training or being scored." },
  { kind: "chat-export", title: "Chat model exports", where: "/train/chat-tuning", place: "Train, Fine-tune a chat model",
    what: "Each saved step's export: the two FP32 copies the merge step wrote, the GGUF files and receipts from the convert and check steps, and the Modelfile Import used. A model you imported into Ollama is Ollama's own copy: deleting the export leaves it there, and the lab never removes it. Remove it with ollama rm and its name. An export cannot be deleted while a step is writing into it." },
  { kind: "gpt2-copy", title: "GPT-2 copies", where: "/train/fine-tune", place: "Train, Fine-tune",
    what: "Each admitted GPT-2 model: the lab's own copy of the model files, with the record of the checks made when it was admitted. A copy that a GPT-2 preparation or run names cannot be deleted while that record exists. A copy made by other GPT-2 code than the lab has now can no longer be opened, and says so." },
  { kind: "gpt2-preparation", title: "GPT-2 preparations", where: "/train/fine-tune", place: "Train, Fine-tune",
    what: "Each GPT-2 preparation of a prose dataset: the training and validation documents as prepared and the record of what was left out, made from one copy and one dataset. A preparation a GPT-2 run was started from cannot be deleted while that run exists." },
  { kind: "qwen-copy", title: "Qwen copy", where: "/train/chat-tuning", place: "Train, Fine-tune a chat model",
    what: "The lab's checked copy of the Qwen3-0.6B model files that the chat lesson and training on your own examples read. It cannot be deleted while a chat lesson run or an own-examples preparation or training run names it. The chat lesson's prepared inputs kept beside it stay." },
  { kind: "hub-lesson-download", title: "Hub lesson downloads", where: "/hub-model/card", place: "Use a model from the Hub, Read the card",
    what: "The CLIPSeg model files and the example picture that Use a model from the Hub downloaded, each checked by its size and SHA-256 and kept read-only. Deleting them frees the space; download them again from the card step. Nothing is deleted while they are being downloaded, checked or read by a run." },
  { kind: "qwen-example-set", title: "Own example sets", where: "/train/fine-tune", place: "Train, Fine-tune, Own chat examples for Qwen",
    what: "Each saved set of your own chat examples: the file you uploaded, the checked rows, and the record of what was saved and whether it may be used, which can hold private text. A set that an own-examples preparation, training run or comparison names cannot be deleted while that record exists, and none is deleted while its examples are being read." },
  { kind: "qwen-preparation", title: "Own-examples preparations", where: "/train/fine-tune", place: "Train, Fine-tune, Own chat examples for Qwen",
    what: "Each preparation of your own chat examples: the token IDs and labels made from your examples, and its job folder with the custody records. A preparation a training run was made from cannot be deleted while that run exists." },
  { kind: "qwen-training-run", title: "Own-examples training runs", where: "/train/fine-tune", place: "Train, Fine-tune, Own chat examples for Qwen",
    what: "Each short training run on your own examples: its record (losses, the base model's hash before and after) and its job folder, which holds the adapter saves. A run a held-back comparison names cannot be deleted while that comparison exists." },
  { kind: "qwen-evaluation", title: "Own-examples comparisons", where: "/train/fine-tune", place: "Train, Fine-tune, Own chat examples for Qwen",
    what: "Each held-back comparison of a training run: every held-back row's exact input and both replies (which can hold your examples' text), and its job folder with the custody records." },
  { kind: "qwen-export", title: "Own-examples exports", where: "/train/fine-tune", place: "Train, Fine-tune, Own chat examples for Qwen",
    what: "Each own-examples save's export: the two FP32 copies, the GGUF files and receipts, and the Modelfile Import used. A model you imported into Ollama stays there; remove it with ollama rm and its name. An export cannot be deleted while a step is writing into it." },
  { kind: "remote-run-export", title: "Exports for Workers AI", where: "/train/run-elsewhere", place: "Train, Run elsewhere",
    what: "Each export of an adapter for Cloudflare Workers AI: the two files Workers AI asks for (the adapter's numbers, learnt from the text it was trained on) and the lab's report of every check made on them. The lab sends them only when you press Send to Cloudflare on Train, Run elsewhere. One can be made only from a saved Mistral adapter run: no other adapter the lab trains has a base Workers AI accepts. Deleting one here deletes nothing on Cloudflare, and its deploy records stay: delete a fine-tune there first, from its deploy record. An export cannot be deleted while one is being written." },
  { kind: "remote-run-mistral-files", title: "Mistral 7B model files", where: "/train/run-elsewhere", place: "Train, Run elsewhere",
    what: "The 12 downloaded files of Mistral 7B Instruct v0.2 (about 14.5 GB) and the lab's receipt for them. Download them again from Train, Run elsewhere. The files cannot be deleted while they are being downloaded or checked; the lab does not know whether a training command you started in a terminal is still reading them, so stop it first." },
  { kind: "remote-run-mistral-run", title: "Mistral adapter runs", where: "/train/run-elsewhere", place: "Train, Run elsewhere",
    what: "Each Mistral adapter run: its report (losses, times, memory) and its adapter saves, the numbers learnt from the lab's authored support-desk examples; a probe's folder holds only its report. An export made from a run keeps its own copy of the adapter. The lab does not know whether a training command you started in a terminal is still writing a run, so let it finish first." },
  { kind: "notes-snapshot", title: "Notes snapshots", where: "/datasets", place: "Datasets",
    what: "Each numbered snapshot of an imported notes export. Snapshots of one collection share the text of pages they hold in common, so deleting one removes only the text no other snapshot of that collection holds. A snapshot a dataset was made from cannot be deleted while that dataset exists: the dataset names it as its source. The collection keeps its numbering, so a later import never reuses a deleted snapshot's number." },
  { kind: "knowledge-snapshot", title: "Knowledge document snapshots", where: "/knowledge", place: "Knowledge, Saved evidence and model comparisons",
    what: "Each snapshot is a copy of the passages prepared from a dataset, which can hold private text. Its size here is its own folder; deleting it also deletes every search of it and every answer attempt of it or of those searches, which the question lists." },
  { kind: "knowledge-search", title: "Knowledge search receipts", where: "/knowledge", place: "Knowledge, Saved evidence and model comparisons",
    what: "Each search receipt keeps a question, the search settings and the passages it ranked. Deleting one also deletes every answer attempt made from it, which the question lists; its snapshot stays." },
  { kind: "knowledge-comparison", title: "Knowledge answer attempts", where: "/knowledge", place: "Knowledge, Saved evidence and model comparisons",
    what: "Each answer attempt keeps the exact model input and every answer. Deleting one leaves its search and snapshot. Nothing is deleted while the knowledge-base lab is preparing, searching or answering." },
  { kind: "outpost-chat-set", title: "Outpost case sets", where: "/recorder?view=compare", place: "Outpost recorder, Compare models",
    what: "Each case set holds copies of the recorded requests it froze, which can hold your private documents' passages. Its size here is the set's own file; deleting it also deletes every comparison made from it, which the question lists. A set cannot be deleted while a comparison of it is running." },
  { kind: "outpost-chat-comparison", title: "Outpost model comparisons", where: "/recorder?view=compare", place: "Outpost recorder, Compare models",
    what: "Each comparison keeps every reply, your grades and the exact request and response bytes the lab sent to and received from Ollama. Deleting one leaves its case set. A comparison cannot be deleted while it is running." },
  { kind: "recorder-session", title: "Recorder captures", where: "/recorder?view=captures", place: "Outpost recorder, Saved captures",
    what: "Each saved recorder session: its manifest, every recorded request and reply, its documents and the saved Outpost observations, which can hold private questions and passages. A capture cannot be deleted while its session runs or its work has not settled. An export made earlier is its own copy and stays." },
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
            {row.note ? <p className="section__note" role="note">{row.note}</p> : null}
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
