import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { createDataset, datasetIsUsable, datasetQuery, datasetsQuery } from "../../../api/datasetQueries";
import { Explained } from "../../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { catalogueKey, knowledge, knowledgePath } from "../api";
import { recordName, Table } from "../Teaching";
import type { Snapshot } from "../types";
import { compareRecords, recipe, sampleNotes, type Edition } from "./evidence";
import { ActionStatus, finished, pause, useLessonAction } from "./work";
import { shortId } from "../../../components/recordNames";

export type Publication = { snapshot: Snapshot; finishedAt: string | null };
const labels: Record<Edition, string> = { original: "Original edition", revised: "Edited edition", removed: "Deletion edition" };

export function SourceDiff({ before, after }: { before: Snapshot; after: Snapshot }) {
  return <details className="kb-details" open><summary>Which source records changed?</summary>
    <p>Names, archive member paths and splits identify a record when each occurs once. Matching records use their content digests. A renamed or ambiguous record appears as a removal and an addition.</p>
    <Table label="Source records across editions" headings={["Document and split", "Change", "Before", "After"]}>
      {compareRecords(before, after).map((row, i) => <tr key={i}>
        <th scope="row">{recordName((row.after ?? row.before)!)} · {(row.after ?? row.before)!.split}</th>
        <td>{row.status}</td><td>{row.before?.text ?? "Absent"}</td><td>{row.after?.text ?? "Absent"}</td>
      </tr>)}
    </Table></details>;
}

export function EditionPanel({ edition, previous, canPublish, onDraft, onPublished }: {
  edition: Edition; previous?: Snapshot | undefined; canPublish: boolean;
  onDraft: () => void; onPublished: (result: Publication) => void;
}) {
  const action = useLessonAction(), client = useQueryClient();
  const [datasetId, setDataset] = useState("");
  const [consent, setConsent] = useState(false);
  const [draft, setDraft] = useState<Snapshot>();
  const [importedId, setImportedId] = useState("");
  const datasets = useQuery(datasetsQuery);
  const options = datasets.data?.filter(datasetIsUsable) ?? [];
  const selected = options.find(dataset => dataset.id === datasetId);
  const label = labels[edition];
  const notes = sampleNotes(edition);
  async function preview() {
    await action.run("Importing and checking this edition", async ({signal}) => {
      let id = datasetId || importedId;
      if (!id) {
        let dataset = await createDataset({ name: `Changed note · ${label}`, sources: notes, private: false });
        signal.throwIfAborted();
        setImportedId(dataset.id);
        while (dataset.status === "building") {
          await pause(signal);
          dataset = await datasetQuery(dataset.id).queryFn({ signal });
        }
        if (!datasetIsUsable(dataset)) throw new Error("This edition could not finish importing. Inspect its record in Datasets.");
        id = dataset.id;
        void client.invalidateQueries({ queryKey: datasetsQuery.queryKey });
      }
      signal.throwIfAborted();
      const snapshot = await knowledge.preview({ dataset_id: id, recipe, confirm_private: consent });
      signal.throwIfAborted();
      if (snapshot.dataset.id !== id) throw new Error("The preview is from another dataset.");
      if (previous?.id === snapshot.id) throw new Error("This edition is already the active snapshot. Choose a different dataset or import the edited notes.");
      setDraft(snapshot); onDraft();
    });
  }
  async function publish(draft: Snapshot) {
    await action.run("Publishing this edition", async a => {
      const job = await knowledge.prepare({ dataset_id: draft.dataset.id, recipe, confirm_private: consent, expected_digest: draft.digest });
      const { item, finishedAt } = await finished(job, "snapshots", a);
      if (item.id !== draft.id || item.digest !== draft.digest || item.dataset.id !== draft.dataset.id)
        throw new Error("The saved snapshot does not match this draft. The active snapshot is unchanged.");
      void client.invalidateQueries({ queryKey: catalogueKey });
      onPublished({ snapshot: item, finishedAt });
    });
  }
  return <section className="kb-panel" aria-label={label}><h3>{label}</h3>
    <p>{edition === "original" ? "Import a copy of the notes, then publish their searchable snapshot." :
      edition === "revised" ? "Import the edited note into a new dataset. The last published snapshot still holds the earlier words." :
      "Leave Falcon out of a new edition. The previously published notes, training weights and saved conversations keep their own histories."}</p>
    {!draft && <>
      <Explained id="knowledge.note.source">
        {control => <label className="kb-single-field">Edition source<select {...control} value={datasetId} disabled={!!action.busy}
          onChange={e => { setDataset(e.target.value); setConsent(false); }}>
          <option value="">Lesson notes · {label}</option>
          {options.map(item => <option key={item.id} value={item.id}>{item.name}{item.private && " · Private"}</option>)}
        </select></label>}
      </Explained>
      {datasets.isPending && <Loading label="Loading imported editions" />}
      {datasets.isError && <ErrorState error={datasets.error} retry={() => void datasets.refetch()} />}
      {datasets.isSuccess && !options.length && <Empty title="No imported editions yet" hint="Use the lesson notes or import your own edition in Datasets." />}
      <Link to="/datasets">Import your own edition in Datasets</Link>
      {!datasetId && <Table label="Notes in this draft" headings={["File", "Text"]}>
        {notes.map(note => <tr key={note.title}><th scope="row">{note.title}</th><td>{note.text}</td></tr>)}
      </Table>}
      {selected?.private && <Explained id="knowledge.note.consent">
        {control => <label><input {...control} type="checkbox" checked={consent} disabled={!!action.busy} onChange={e => setConsent(e.target.checked)} />
          I agree to copy this private dataset into the local lesson.</label>}
      </Explained>}
      {datasetId ? <Explained action="knowledge.note.preview_imported">
        {control => <button {...control} className="button" disabled={!!action.busy || (!!selected?.private && !consent) || !selected}
          onClick={() => void preview()}>Preview imported edition</button>}
      </Explained> : <><p className="section__note">Importing makes a new public dataset from these lesson notes. It stays in Datasets, with the rest of your datasets, until you delete it there.</p>
      <Explained action="knowledge.note.preview">
        {control => <button {...control} className="button" disabled={!!action.busy}
          onClick={() => void preview()}>Import lesson notes and preview</button>}
      </Explained></>}
    </>}
    {draft && <>
      <p>Draft dataset <code>{draft.dataset.id}</code> · {draft.totals.records} source records · {draft.totals.chunks} searchable passages.
        The lab splits each document into training and validation text and indexes both.</p>
      {previous && <SourceDiff before={previous} after={draft} />}
      {!canPublish && <p role="status">Search the old snapshot below before publishing the edited edition.</p>}
      {edition === "original" ? <Explained action="knowledge.note.publish">
        {control => <button {...control} className="button button--primary" disabled={!!action.busy || !canPublish} onClick={() => void publish(draft)}>Publish original edition</button>}
      </Explained> : edition === "revised" ? <Explained action="knowledge.note.publish_edited">
        {control => <button {...control} className="button button--primary" disabled={!!action.busy || !canPublish} onClick={() => void publish(draft)}>Publish edited edition</button>}
      </Explained> : <Explained action="knowledge.note.publish_deletion">
        {control => <button {...control} className="button button--primary" disabled={!!action.busy || !canPublish} onClick={() => void publish(draft)}>Publish deletion edition</button>}
      </Explained>}
    </>}
    <ActionStatus action={action} />
    {previous && <p>Last published copy available in <Link to={knowledgePath("snapshots", previous.id)}>snapshot {shortId(previous.id, "knowledge")}</Link>.</p>}
  </section>;
}
