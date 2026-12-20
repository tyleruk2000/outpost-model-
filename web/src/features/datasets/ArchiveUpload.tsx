import { useEffect, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import { useLimits } from "../../api/limits";
import { ErrorState } from "../../components/StateViews";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { type AddSource } from "./SourceFields";
import { NotesSnapshot } from "./NotesSnapshot";
import { formatBytes, formatCount } from "../../components/format";

type Entry = { path: string; bytes: number; selectable: boolean; reason: string | null };
type Preview = { name: string; entries: Entry[] };
type Imported = { id: string; name: string; archive_name: string; archive_path: string };

export function ArchiveUpload({ id, onAdd, onDone, onPendingChange }: { id: string; onAdd: AddSource; onDone: () => void; onPendingChange?: (pending: boolean) => void }) {
  const [preview, setPreview] = useState<Preview>();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [error, setError] = useState<unknown>();
  const [attempt, setAttempt] = useState(0);
  const [busy, setBusy] = useState(false);
  const [column, setColumn] = useState("");
  const includeHelp = useExplained("datasets.zip.include");
  const rowId = useId();
  const importing = useRef(false);
  const controller = useRef<AbortController | null>(null);
  // The server's limit on one upload (`GET /api/limits`); `UploadSources` shows its loading and error states.
  const fileLimit = useLimits().data?.datasets.upload_file_bytes;

  useEffect(() => {
    const abort = new AbortController();
    setError(undefined); setPreview(undefined);
    void api.get<Preview>(`/api/uploads/${id}/archive`, { signal: abort.signal }).then(value => {
      if (abort.signal.aborted) return;
      setPreview(value);
      // Structured exports need an explicit column choice; page prose can be used directly.
      setSelected(new Set(value.entries.filter(item => item.selectable && !/\.(csv|jsonl|json|parquet)$/i.test(item.path)).map(item => item.path)));
    }).catch(cause => { if (!abort.signal.aborted) setError(cause); });
    return () => { abort.abort(); controller.current?.abort(); };
  }, [id, attempt]);
  const readable = preview?.entries.filter(item => item.selectable) ?? [];
  const structured = [...selected].some(path => /\.(csv|jsonl|json|parquet)$/i.test(path));
  async function add() {
    if (importing.current || !preview || !selected.size || (structured && !column.trim())) return;
    importing.current = true; setBusy(true); setError(undefined); onPendingChange?.(true);
    const abort = new AbortController(); controller.current = abort;
    try {
      const result = await api.post<{ uploads: Imported[] }>(`/api/uploads/${id}/archive`,
        { members: preview.entries.filter(item => selected.has(item.path)).map(item => item.path) }, { signal: abort.signal });
      if (abort.signal.aborted) return;
      for (const file of result.uploads) onAdd({ type: "upload", id: file.id, ...(column.trim() ? { text_column: column.trim() } : {}) },
        `${file.archive_name} / ${file.archive_path}`);
      onDone();
    } catch (cause) { if (!abort.signal.aborted) setError(cause); }
    finally { importing.current = false; onPendingChange?.(false); if (!abort.signal.aborted) setBusy(false); }
  }
  return <div className="archive-upload" aria-label="ZIP contents">
    {error != null && <ErrorState error={error} />}
    {!preview ? error != null ? <Explained action="datasets.zip.retry">
      {control => <button {...control} type="button" className="button" onClick={() => setAttempt(value => value + 1)}>Retry ZIP preview</button>}
    </Explained>
      : <p role="status">Reading ZIP contents…</p> : <>
      <p><strong>Choose files from {preview.name}</strong></p>
      <p>These are the files inside the ZIP. Add your selection, then choose Make dataset to read, clean and split their text. Training starts separately.</p>
      <p>A Notion export is a snapshot: editing Notion later does not change this dataset. Images and nested ZIPs are skipped. Table files (CSV, JSON lines, JSON and Parquet) need a text column or field; they start unselected.</p>
      {!readable.length && <p role="status">No readable files in this ZIP. Export your notes as Markdown &amp; CSV.</p>}
      <div className="source-chips">
        <button type="button" className="button button--small" data-no-explain="selection" disabled={busy || !readable.length}
          onClick={() => setSelected(new Set(readable.map(item => item.path)))}>Select all readable files</button>
        <button type="button" className="button button--small" data-no-explain="selection" disabled={busy || !selected.size} onClick={() => setSelected(new Set())}>Clear selection</button>
        <span role="status">{selected.size} selected · {preview.entries.length - readable.length} skipped · {preview.entries.reduce((total, entry) => selected.has(entry.path) ? total + entry.bytes : total, 0).toLocaleString("en-GB")} expanded bytes selected</span>
      </div>
      {preview.entries.length > 0 && <><ControlHelp {...includeHelp.help} /><p className="section__note">Each row is one path inside the ZIP. Bytes gives its expanded size before text extraction and cleaning. The lab learns the final text length of a checked file during dataset preparation.</p><div className="archive-upload__table" tabIndex={0} role="region" aria-label="Files inside ZIP">
        <table className="data-table"><caption>File paths and sizes before text preparation</caption><thead><tr><th scope="col" id={`${rowId}-include`}>Include</th><th scope="col">File</th><th scope="col">Bytes</th><th scope="col">Status</th></tr></thead>
          <tbody>{preview.entries.map((item, index) => <tr key={item.path}>
            <td>{item.selectable ? <input type="checkbox" aria-labelledby={`${rowId}-include ${rowId}-${index}`} data-explain="datasets.zip.include"
              aria-describedby={includeHelp.control["aria-describedby"]} disabled={busy}
              checked={selected.has(item.path)} onChange={() => setSelected(current => {
                const next = new Set(current); if (next.has(item.path)) next.delete(item.path); else next.add(item.path); return next;
              })} /> : "—"}</td>
            <th scope="row" id={`${rowId}-${index}`}>{item.path}</th><td>{formatCount(item.bytes)}</td><td>{item.reason ?? "Available; text checked when dataset is made"}</td>
          </tr>)}</tbody></table>
      </div></>}
      <details><summary>ZIP size limits</summary><p>Up to {fileLimit !== undefined && `${formatBytes(fileLimit)} uploaded, `}2,048 entries, 16 MiB per file and 64 MiB expanded in total. Very highly compressed archives, encrypted files and unsafe paths are refused. For larger exports, unzip locally and use a folder source.</p></details>
      {structured && <><Explained id="datasets.zip.column">
        {control => <label className="field"><span className="field__label">Text column for selected ZIP files</span>
          <input {...control} className="field__input" name="archive_column" value={column}
            maxLength={200} onChange={event => setColumn(event.target.value)} disabled={busy} /></label>}
      </Explained>
        <p>Enter the column or field that contains the text to learn from. One choice applies to all selected table files.</p></>}
      <Explained action="datasets.zip.add">
        {control => <button {...control} className="button" type="button" disabled={busy || !selected.size || (structured && !column.trim())} onClick={() => void add()}>
          {busy ? "Adding selected files…" : "Add selected files"}</button>}
      </Explained>
      {readable.length > 0 && <NotesSnapshot uploadId={id} zipName={preview.name} selected={selected} column={column} onAdd={onAdd} onDone={onDone} />}
    </>}
  </div>;
}
