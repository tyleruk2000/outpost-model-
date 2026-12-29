import { useMutation, useQuery } from "@tanstack/react-query";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { useMemo, useState } from "react";
import { Link } from "react-router";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatBytes } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { datasetIsUsable, datasetsQuery } from "../../api/datasetQueries";
import { knowledge } from "./api";
import { ChunkPicture } from "./ChunkPicture";
import { codePoints, Developer, recordName, rowsInWords, splitTitle, Table, Text, wallDuration } from "./Teaching";
import type { Chunk, JobStatus, Level, Snapshot, SourceRecord } from "./types";
import { shortId } from "../../components/recordNames";

const upperFirst = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

const boundary: Record<Chunk["boundary"], string> = {
  paragraph: "Paragraph break", whitespace: "Whitespace", hard_limit: "Size limit", record_end: "End of record",
};

/** Measured on the built-in sample (server/modellab/datasets/sample.txt): 44/0 makes 480 chunks; 42/0 makes 506;
 * 41/0, 44/4 and 48/8 go over the 512-chunk limit (server/modellab/knowledge/limits.py). */
export const shortPassages = { size: 44, overlap: 0, sampleChunks: 480 } as const;

type Props = {
  snapshot?: Snapshot | undefined; preparationJob?: JobStatus | undefined; waiting: boolean; level: Level; busy: boolean;
  onJob: (job: JobStatus) => void;
};

export function Preparation({ snapshot, preparationJob, waiting, level, busy, onJob }: Props) {
  const query = useQuery(datasetsQuery);
  const shortPreset = useExplained("knowledge.prepare.short_preset", "action");
  const [datasetId, setDatasetId] = useState(snapshot?.dataset.id ?? "");
  const [size, setSize] = useState(String(snapshot?.recipe.size ?? 600));
  const [overlap, setOverlap] = useState(String(snapshot?.recipe.overlap ?? 80));
  const [consent, setConsent] = useState(false);
  const datasets = query.data?.filter(datasetIsUsable) ?? [];
  const dataset = datasets.find(item => item.id === datasetId);
  const request = { dataset_id: datasetId, recipe: { size: Number(size), overlap: Number(overlap) }, confirm_private: consent };
  const valid = !!dataset && size !== "" && overlap !== "" && Number.isInteger(Number(size)) &&
    Number.isInteger(Number(overlap)) && Number(size) >= 32 && Number(size) <= 2000 &&
    Number(overlap) >= 0 && Number(overlap) <= Math.floor(Number(size) / 2) && (!dataset.private || consent);
  const preview = useMutation({ mutationFn: knowledge.preview });
  const save = useMutation({ mutationFn: knowledge.prepare, onSuccess: onJob });
  const reviewed = preview.data && JSON.stringify(preview.variables) === JSON.stringify(request) ? preview.data : undefined;
  const preparationMs = preparationJob?.kind === "prepare" && preparationJob.state === "complete" &&
    preparationJob.result_id === snapshot?.id && preparationJob.finished_at ?
    Date.parse(preparationJob.finished_at) - Date.parse(preparationJob.started_at) : undefined;

  return <div className="kb-stack">
    <section className="kb-panel">
      <div className="kb-head"><h2>Prepare documents</h2><Link to="/datasets">Import documents in Datasets</Link></div>
      <p className="note">New here? The <Link to="/knowledge/changed-note">Change a note experiment</Link> imports two short notes for you, so you can try every step on a tiny example first.</p>
      <p>Import your own notes first, for example a manual Notion Markdown &amp; CSV export. Choose the resulting <GlossaryTerm term="Dataset">dataset</GlossaryTerm> here. The lab copies saved text from its training and validation splits into records for search. Preparing these records leaves model weights unchanged.</p>
      {query.isPending && <Loading label="Loading ready datasets" />}
      {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
      {query.isSuccess && !datasets.length && <Empty title="No ready datasets" hint="Import local documents or prepare a dataset first, or let the Change a note experiment import two short notes for you."
        action={<Link to="/knowledge/changed-note">Open the Change a note experiment</Link>} />}
      <form className="kb-stack" onSubmit={event => { event.preventDefault(); if (valid && !busy) { save.reset(); preview.mutate(request); } }}>
        <fieldset disabled={busy || preview.isPending || save.isPending} className="kb-fields">
          <Explained id="knowledge.prepare.dataset">
            {control => <label>Ready dataset<select {...control} value={datasetId} onChange={event => {
              setDatasetId(event.target.value); setConsent(false); preview.reset(); save.reset();
            }}>
              <option value="">Choose a ready dataset</option>
              {datasetId && !dataset && <option value={datasetId} disabled>Saved dataset {shortId(datasetId, "dataset")} unavailable</option>}
              {datasets.map(item => <option key={item.id} value={item.id}>{item.name}{item.private ? " · Private" : ""}</option>)}
            </select></label>}
          </Explained>
          <Explained id="knowledge.prepare.size">
            {control => <label>Chunk size (characters)<input {...control} type="number" min={32} max={2000} value={size} required
              onChange={event => { setSize(event.target.value); preview.reset(); }} /></label>}
          </Explained>
          <Explained id="knowledge.prepare.overlap">
            {control => <label>Overlap (characters)<input {...control} type="number" min={0} max={Math.floor(Number(size) / 2)} value={overlap} required
              onChange={event => { setOverlap(event.target.value); preview.reset(); }} /></label>}
          </Explained>
          <div className="explained">
            <button className="button button--small kb-field-action" type="button" {...shortPreset.control} data-action="knowledge.prepare.short_preset"
              onClick={() => {
                setSize(String(shortPassages.size)); setOverlap(String(shortPassages.overlap)); preview.reset(); save.reset();
              }}>Use short passages for small models</button>
            <ControlHelp {...shortPreset.help} />
          </div>
        </fieldset>
        {dataset?.private && <Explained id="knowledge.prepare.consent">
          {control => <label className="kb-check"><input {...control} type="checkbox" checked={consent}
            disabled={busy || preview.isPending || save.isPending} onChange={event => setConsent(event.target.checked)} />
            I agree to copy this private text into the local knowledge snapshot.
          </label>}
        </Explained>}
        <p className="section__note">A chunk is a passage search can return. The lab cuts near paragraph or word breaks and repeats some characters across a cut so nearby words stay together. Overlap can be up to half the chunk size.</p>
        {dataset && valid && !reviewed && <ChunkPicture datasetId={dataset.id} datasetName={dataset.name} size={Number(size)} overlap={Number(overlap)} />}
        <div className="kb-actions"><Explained action="knowledge.prepare.preview">
          {control => <button {...control} className="button" disabled={!valid || busy || preview.isPending || save.isPending}>
            Preview document snapshot</button>}
        </Explained>
          {reviewed && <Explained action="knowledge.prepare.save">
            {control => <button {...control} className="button button--primary" type="button"
              disabled={busy || save.isPending || preview.isPending || snapshot?.digest === reviewed.digest}
              onClick={() => save.mutate({ ...request, expected_digest: reviewed.digest })}>Save document snapshot</button>}
          </Explained>}
        </div>
      </form>
      {preview.isPending && <Loading label="Preparing the preview" />}
      {preview.isError && <ErrorState error={preview.error} />}
      {save.isError && <ErrorState error={save.error} />}
      {reviewed && !snapshot?.id && <p role="status">{reviewed.totals.records} prepared {reviewed.totals.records === 1 ? "record" : "records"} · {reviewed.totals.chunks} chunks · {formatBytes(reviewed.totals.utf8_bytes)} of saved text</p>}
      <p className="section__note">One snapshot can hold up to 512 <GlossaryTerm term="Kibibyte">KiB</GlossaryTerm> of text, 128 records and 512 passages. For a larger collection, choose fewer notes and import them as a separate dataset.</p>
      {level === "Developer" && <Developer label="Preview request (POST /api/knowledge/preview)" value={request}
        source="server/modellab/knowledge/source.py" />}
    </section>
    {waiting && <Loading label="Loading the saved snapshot" />}
    {(reviewed || snapshot) && <SnapshotEvidence key={(reviewed ?? snapshot)!.id} snapshot={(reviewed ?? snapshot)!}
      saved={!(reviewed && reviewed.id !== snapshot?.id)} preparationMs={preparationMs} level={level} />}
  </div>;
}

const rangeContext = 120;
export function PassageSpan({ record, chunk, overlap }: { record: SourceRecord; chunk: Chunk; overlap: number }) {
  const before = codePoints(record.text, Math.max(0, chunk.start - rangeContext), chunk.start);
  const selected = codePoints(record.text, chunk.start, chunk.end);
  const after = codePoints(record.text, chunk.end, chunk.end + rangeContext);
  return <div className="kb-stack">
    <Text label="Recorded source span">{chunk.start > rangeContext ? "…" : ""}{before}
      <mark className="kb-mark">{overlap > 0 && <span className="kb-overlap">{codePoints(selected, 0, overlap)}</span>}
        {codePoints(selected, overlap)}</mark>{after}{chunk.end + rangeContext < record.characters ? "…" : ""}</Text>
    <p className="section__note">Highlight covers characters {chunk.start}–{chunk.end} of this record (start included, end excluded).
      {overlap > 0 && ` The underlined first ${overlap} characters overlap the previous chunk.`}</p>
  </div>;
}

function SnapshotEvidence({ snapshot, saved, preparationMs, level }: {
  snapshot: Snapshot; saved: boolean; preparationMs: number | undefined; level: Level;
}) {
  const [recordId, selectRecord] = useState(snapshot.records[0]?.id ?? "");
  const [chunkId, selectChunk] = useState("");
  const record = snapshot.records.find(item => item.id === recordId);
  const group = useMemo(() => snapshot.chunks.filter(chunk => chunk.record_id === recordId), [snapshot.chunks, recordId]);
  const selected = group.find(item => item.id === chunkId) ?? group[0];
  const index = selected ? group.indexOf(selected) : -1;
  const previous = group[index - 1];
  const overlap = selected && previous ? Math.max(0, previous.end - selected.start) : 0;
  const source = record?.source_index != null ? snapshot.dataset.sources[record.source_index] : undefined;
  const max = Math.max(1, record?.characters ?? 1);

  return <section className="kb-panel" aria-label="Document snapshot evidence">
    <div className="kb-head"><h2>{saved ? "Saved snapshot" : "Snapshot preview"}</h2><span>{snapshot.private ? "Private copy" : "Local copy"}</span></div>
    <p><strong>{snapshot.dataset.name}</strong> · {snapshot.totals.records} records · {snapshot.totals.chunks} chunks · {snapshot.totals.characters} characters · {formatBytes(snapshot.totals.utf8_bytes)}</p>
    {saved && <>
      <dl className="kb-stats"><div><dt>Preparation wall time</dt><dd>{wallDuration(preparationMs)}</dd></div></dl>
      <p className="section__note">Elapsed time from the start of the preparation job through saving this snapshot.</p>
    </>}
    <p className="section__note">Both splits keep their saved boundaries. A document index applies only within one split.
      {snapshot.totals.empty_records > 0 && ` ${snapshot.totals.empty_records} empty records produce no chunks.`}
      {snapshot.totals.separator_characters > 0 && ` ${snapshot.totals.separator_characters} characters between records are excluded from chunks.`}</p>
    {snapshot.row_groups && <p className="section__note">This dataset keeps each row of a Hugging Face Hub split as a document.
      {snapshot.row_groups.rows_per_record === 1 ? <> Its rows fit within the 128 records a knowledge source reads, so each record holds
        one row: a <GlossaryTerm term="row group">row group</GlossaryTerm> of one.</> : <> To stay within the 128 records a knowledge
        source reads, each record holds {snapshot.row_groups.rows_per_record} consecutive rows of the training or the held-back part of
        the split (the last of each part can hold fewer): a <GlossaryTerm term="row group">row group</GlossaryTerm>. The rows keep the
        blank line between them, so a passage can run from one row into the next.</>} Rows are numbered from 1 among the rows the
      dataset kept, the held-back rows after the training rows. A row it left out (an empty one, or one cleaning dropped) has no
      number, so a number can differ from the row's place in the Hub split.</p>}
    <div className="kb-fields"><Explained id="knowledge.prepare.record">
      {control => <label>Prepared record<select {...control} value={recordId} onChange={event => selectRecord(event.target.value)}>
        {snapshot.records.map((item, i) => <option key={item.id} value={item.id}>{i + 1} · {splitTitle[item.split]} · {recordName(item)}</option>)}
      </select></label>}
    </Explained>
    {group.length > 0 && <Explained id="knowledge.prepare.chunk">
      {control => <label>Chunk to inspect<select {...control} value={selected?.id} onChange={event => selectChunk(event.target.value)}>
        {group.map((item, i) => <option key={item.id} value={item.id}>{i + 1} · characters {item.start}–{item.end}</option>)}
      </select></label>}
    </Explained>}</div>
    {record && <div className="kb-stack">
      <p>{splitTitle[record.split]} · {record.rows ? `${upperFirst(rowsInWords(record.rows))} of a Hugging Face Hub split` :
        record.origin === "flattened_split" ? "Whole saved split" : "Prepared document"} · {record.characters} characters · {formatBytes(record.utf8_bytes)}</p>
      {/* Not for whole Hub rows: a row group, or an import of Hub rows, which keeps each row as a document without numbers. */}
      {record.split === "val" && !record.rows && !(source?.kind === "hub" && source.portable_import) && <p className="section__note">The held-back part of each document starts where the
        last tenth of its characters begins, so its first passage can begin in the middle of a word.</p>}
      {source && <p className="section__note">Recorded source <strong>{source.label}</strong>
        {source.archive_name && <> · Archive <code>{source.archive_name}</code> · Member <code>{source.archive_path}</code></>}</p>}
      <svg className="kb-span-map" viewBox="0 0 100 16" preserveAspectRatio="none" role="img"
        aria-label={selected ? `Selected chunk covers characters ${selected.start} to ${selected.end} of ${max}` : "This record has no chunks"}>
        <rect width="100" height="16" rx="2" className="kb-map-track" />
        {group.map((item, i) => <rect key={item.id} x={100 * item.start / max} width={100 * item.characters / max}
          y={i % 2 ? 9 : 2} height={5} className={selected?.id === item.id ? "kb-map-active" : "kb-map-other"} />)}
      </svg>
      {selected ? <><PassageSpan chunk={selected} record={record} overlap={overlap} />
        <p className="section__note">{boundary[selected.boundary]} · {selected.characters} characters · {selected.utf8_bytes} UTF-8 bytes</p></> :
        <Empty title="No passages in this record" hint="Choose another record to inspect a chunk." />}
      <details className="kb-details"><summary>Read the whole prepared record</summary><Text>{record.text}</Text></details>
    </div>}
    {level !== "Beginner" && <Table label="Exact spans in the selected record"
      headings={["Chunk", "Start", "End", "Overlap", "Characters", "UTF-8 bytes", "Boundary"]}>
      {group.map((item, i) => <tr key={item.id} data-selected={item.id === selected?.id}>
        <th scope="row"><button type="button" className="button button--small" aria-pressed={item.id === selected?.id} data-no-explain="selection"
          onClick={() => selectChunk(item.id)}>{i + 1}</button></th>
        <td>{item.start}</td><td>{item.end}</td><td>{Math.max(0, (group[i - 1]?.end ?? 0) - item.start)}</td>
        <td>{item.characters}</td><td>{item.utf8_bytes}</td><td>{boundary[item.boundary]}</td>
      </tr>)}
    </Table>}
    {level !== "Beginner" && <details className="kb-details"><summary>Saved split identities and word index</summary>
      <Table label="Saved splits" headings={["Split", "Characters", "UTF-8 bytes", "Separators", "Text digest"]}>
        {snapshot.dataset.splits.map(split => <tr key={split.split}><th scope="row">{splitTitle[split.split]}</th>
          <td>{split.characters}</td><td>{split.utf8_bytes}</td><td>{split.separator_characters}</td><td><code>{split.text_sha256}</code></td></tr>)}
      </Table>
      <p>{snapshot.lexical.chunk_count} indexed chunks, {snapshot.lexical.total_terms} normalised words and {snapshot.lexical.average_chunk_length} words per chunk on average.</p>
    </details>}
    {level === "Developer" && <Developer label="Snapshot identity and exact recipe" source="server/modellab/knowledge/chunks.py"
      value={{ id: snapshot.id, digest: snapshot.digest, dataset: snapshot.dataset, recipe: snapshot.recipe, selected }} />}
  </section>;
}
