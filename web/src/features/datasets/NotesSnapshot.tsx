import { useEffect, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import { ErrorState } from "../../components/StateViews";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Explained } from "../../components/ControlHelp";
import { type AddSource } from "./SourceFields";
import "./notes.css";

/** One file of a notes export as the server recorded it (notes_snapshots.describe_member). */
export type NotesPage = {
  path: string; title: string; notion_id: string | null; parents: string[]; bytes: number; sha256: string;
  kind: "page" | "database" | "attachment" | "unreadable"; text_sha256: string | null; chars: number | null;
  rows: number | null; reason: string | null;
};
export type NotesChange = {
  status: "added" | "removed" | "changed" | "renamed" | "unchanged"; title: string; path: string; kind: NotesPage["kind"];
  previous_path?: string | null; lines: { op: "added" | "removed"; text: string }[]; lines_cut?: boolean;
};
export type NotesSnapshotRecord = {
  collection_id: string; collection: string; number: number; previous: number | null; made_at: string;
  zip_name: string; zip_sha256: string; pages: NotesPage[]; counts: Record<NotesPage["kind"], number>;
  unchanged: boolean; changes: NotesChange[] | null;
};

const STATUS_WORDS: Record<NotesChange["status"], string> = {
  changed: "Changed", renamed: "Renamed", added: "Added", removed: "Removed", unchanged: "Unchanged",
};
const ORDER: NotesChange["status"][] = ["changed", "renamed", "added", "removed", "unchanged"];
const plural = (count: number, one: string, many = `${one}s`) => `${count.toLocaleString("en-GB")} ${count === 1 ? one : many}`;

/** Save a Notion export as the next numbered snapshot of a collection, show what changed
 * since the previous one, and add chosen pages from exactly that snapshot to the draft. */
export function NotesSnapshot({ uploadId, zipName, selected, column, onAdd, onDone }: {
  uploadId: string; zipName: string; selected: Set<string>; column: string; onAdd: AddSource; onDone: () => void;
}) {
  const [collection, setCollection] = useState(zipName.replace(/\.zip$/i, ""));
  const [snapshot, setSnapshot] = useState<NotesSnapshotRecord>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const result = useRef<HTMLParagraphElement>(null);
  const headingId = useId();
  // Bring the result into view and move focus to it, so keyboard and screen-reader users land on it.
  useEffect(() => {
    if (!snapshot) return;
    result.current?.scrollIntoView?.({ block: "nearest" });
    result.current?.focus();
  }, [snapshot]);

  async function save() {
    if (busy || !collection.trim()) return;
    setBusy(true); setError(undefined);
    try {
      const made = await api.post<NotesSnapshotRecord>("/api/notes/snapshots", { upload_id: uploadId, collection: collection.trim() });
      setSnapshot(made);
    } catch (cause) { setError(cause); } finally { setBusy(false); }
  }
  const withText = snapshot ? snapshot.pages.filter(page => page.text_sha256 && selected.has(page.path)) : [];
  async function addPages() {
    if (!snapshot || busy || !withText.length) return;
    setBusy(true); setError(undefined);
    try {
      const made = await api.post<{ uploads: { id: string; archive_name: string; archive_path: string }[] }>(
        `/api/notes/${snapshot.collection_id}/snapshots/${snapshot.number}/uploads`, { paths: withText.map(page => page.path) });
      const structured = withText.some(page => page.kind === "database");
      for (const file of made.uploads) onAdd({ type: "upload", id: file.id, ...(structured && column.trim() ? { text_column: column.trim() } : {}) },
        `${file.archive_name} / ${file.archive_path}`);
      onDone();
    } catch (cause) { setError(cause); } finally { setBusy(false); }
  }

  return <section className="notes-snapshot" aria-labelledby={headingId}>
    <h3 id={headingId}>Keep this export as a numbered snapshot</h3>
    <p>A <GlossaryTerm term="Notes snapshot"><strong>snapshot</strong></GlossaryTerm> is the export exactly as it is today. Name a collection, and each export you import
      into it later becomes its next snapshot: 1, 2, 3. The lab never rewrites an older one, so a dataset made from
      snapshot 1 keeps snapshot 1&apos;s words even after your notes change. That record of where text came from is
      called <GlossaryTerm term="Provenance">provenance</GlossaryTerm>.</p>
    <ol className="notes-snapshot__flow" aria-label="How an export becomes training text">
      <li><strong>Your notes</strong><span>Pages in Notion</span></li>
      <li><strong>Export ZIP</strong><span>A copy at one moment</span></li>
      <li><strong>Snapshot</strong><span>Numbered, never rewritten</span></li>
      <li><strong>Dataset</strong><span>Training text made from one snapshot</span></li>
    </ol>
    <div className="notes-snapshot__save">
      <Explained id="datasets.notes.collection">
        {control => <label className="field"><span className="field__label">Notes collection</span>
          <input {...control} className="field__input" value={collection} maxLength={100}
            onChange={event => setCollection(event.target.value)} disabled={busy} /></label>}
      </Explained>
      <Explained action="datasets.notes.save">
        {control => <button {...control} type="button" className="button" disabled={busy || !collection.trim()} onClick={() => void save()}>
          {busy && !snapshot ? "Saving snapshot…" : "Save snapshot"}</button>}
      </Explained>
    </div>
    {error != null && <ErrorState error={error} />}
    {snapshot && <SnapshotResult snapshot={snapshot} resultRef={result} />}
    {snapshot && <>
      <p className="section__note">{withText.length
        ? `${plural(withText.length, "ticked page")} with text will be added from snapshot ${snapshot.number}; attachments and unticked files are left out.`
        : "Tick pages in the table above to add them from this snapshot."}</p>
      <Explained action="datasets.notes.add">
        {control => <button {...control} type="button" className="button" disabled={busy || !withText.length} onClick={() => void addPages()}>
          Add selected pages from this snapshot</button>}
      </Explained>
    </>}
  </section>;
}

function SnapshotResult({ snapshot, resultRef }: { snapshot: NotesSnapshotRecord; resultRef: React.RefObject<HTMLParagraphElement | null> }) {
  const { counts } = snapshot;
  const kept = `${plural(counts.page, "page")}, ${plural(counts.database, "database")} (${plural(snapshot.pages.reduce((n, p) => n + (p.rows ?? 0), 0), "row")}), ${plural(counts.attachment, "attachment")} listed but not read${counts.unreadable ? `, ${counts.unreadable} unreadable` : ""}`;
  return <div className="notes-snapshot__result">
    <p ref={resultRef} tabIndex={-1} role="status">
      {snapshot.unchanged
        ? `Every file matches snapshot ${snapshot.number} of ${snapshot.collection}, so no new snapshot was made.`
        : `Saved as snapshot ${snapshot.number} of ${snapshot.collection}: ${kept}.`}
    </p>
    {snapshot.changes ? <Changes changes={snapshot.changes} older={snapshot.previous!} newer={snapshot.number} />
      : !snapshot.unchanged && <p className="section__note">This is the collection&apos;s first snapshot, so there is nothing to compare yet. Import a newer export into the same collection to see what changed.</p>}
  </div>;
}

/** The changes from one snapshot to the next: a count per kind of change, then each file. */
export function Changes({ changes, older, newer }: { changes: NotesChange[]; older: number; newer: number }) {
  const total = (status: NotesChange["status"]) => changes.filter(change => change.status === status).length;
  return <figure className="notes-changes">
    <figcaption>What changed from snapshot {older} to snapshot {newer}. When a file name ends in a 32-character page id,
      files are matched by that id, so a renamed page shows as renamed. A file without one is matched by its path.</figcaption>
    <ul className="notes-changes__counts" aria-label="Changes by kind">
      {ORDER.map(status => <li key={status}><strong>{total(status)}</strong> {STATUS_WORDS[status].toLowerCase()}</li>)}
    </ul>
    <ul className="notes-changes__list">
      {changes.filter(change => change.status !== "unchanged").map(change => <li key={`${change.status}:${change.path}`}>
        <span className={`notes-changes__status notes-changes__status--${change.status}`}>{STATUS_WORDS[change.status]}</span>{" "}
        <strong>{change.title}</strong> <span className="notes-changes__path">{change.path}</span>
        {change.previous_path && <span className="notes-changes__path"> (was {change.previous_path})</span>}
        {change.lines.length > 0 && <details><summary>Show the {plural(change.lines.length, "line")} that differ</summary>
          <table className="data-table notes-changes__lines"><caption>Lines removed from snapshot {older} and added in snapshot {newer}</caption>
            <thead><tr><th scope="col">Change</th><th scope="col">Line</th></tr></thead>
            <tbody>{change.lines.map((line, index) => <tr key={index} className={`notes-changes__line--${line.op}`}>
              <td>{line.op === "added" ? "Added" : "Removed"}</td><td>{line.text || "(blank line)"}</td></tr>)}</tbody></table>
          {change.lines_cut && <p className="section__note">Only the first lines are shown.</p>}
        </details>}
      </li>)}
    </ul>
  </figure>;
}
