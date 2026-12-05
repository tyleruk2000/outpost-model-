import { useEffect, useId, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { Explained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { ErrorState, Loading } from "../../components/StateViews";
import "../../components/PrivateModelConsent.css";
import "./DatasetExport.css";

interface ExportDataset {
  id: string;
  name: string;
  private?: boolean;
}

interface SavedFolder {
  folder: string;
  notice?: string;
}

export function DatasetExport({ dataset }: { dataset: ExportDataset }) {
  return <ExportForm key={JSON.stringify([dataset.id, dataset.name, dataset.private])} dataset={dataset} />;
}

function downloadZip(blob: Blob, id: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `dataset-${id}.zip`;
  document.body.appendChild(link);
  try {
    link.click();
  } finally {
    link.remove();
    // Give the browser time to take ownership of the bytes.
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

function ExportForm({ dataset }: { dataset: ExportDataset }) {
  const title = useId();
  const warning = useId();
  const folderHelp = useId();
  const [folder, setFolder] = useState("");
  const [privateRefusal, setPrivateRefusal] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState("");
  const [explain, setExplain] = useState(false);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const isPrivate = dataset.private === true || !!privateRefusal;
  const blocked = isPrivate && !confirmed;
  const needsConsent = error instanceof ApiError && error.code === "private_dataset";

  async function start(destination?: string) {
    if (active.current || blocked || (destination !== undefined && !destination.trim())) return;
    const control = new AbortController();
    active.current = control;
    setBusy(true);
    setError(null);
    setResult("");
    const path = `/api/datasets/${encodeURIComponent(dataset.id)}/export`;
    const consent = isPrivate && confirmed ? { confirm_private: true } : {};
    try {
      if (destination === undefined) {
        const zip = await api.postBlob(path, consent, { signal: control.signal });
        if (control.signal.aborted) return;
        downloadZip(zip, dataset.id);
        setResult("The ZIP download has started.");
      } else {
        const saved = await api.post<SavedFolder>(path, { folder: destination, ...consent }, { signal: control.signal });
        if (control.signal.aborted) return;
        setResult([`Saved to ${saved.folder}.`, saved.notice].filter(Boolean).join(" "));
      }
    } catch (caught) {
      if (control.signal.aborted) return;
      if (caught instanceof ApiError && caught.code === "private_dataset") {
        setPrivateRefusal(caught.message);
        setConfirmed(false);
      }
      setError(caught);
    } finally {
      active.current = null;
      if (!control.signal.aborted) setBusy(false);
    }
  }

  return (
    <section className="section dataset-export" aria-labelledby={title}>
      <h2 className="section__title" id={title}>Export dataset</h2>
      <p>Save both splits as Parquet, JSON lines and plain text, with a dataset card describing the sources.</p>
      {isPrivate && <div className="private-writing">
        <div id={warning}>
          {needsConsent ? <ErrorState error={error} /> :
            <p>{privateRefusal || `“${dataset.name}” is private. Its export includes the original writing. Anyone with a copy can read it.`}</p>}
        </div>
        <Explained id="datasets.export.confirm_private">
          {control => <label className="choice">
            <input {...control} type="checkbox" checked={confirmed} disabled={busy} aria-describedby={`${control["aria-describedby"]} ${warning}`}
              onChange={event => setConfirmed(event.target.checked)} />
            Export this private dataset
          </label>}
        </Explained>
      </div>}
      <Explained action="datasets.export.download">
        {control => <button {...control} type="button" className="button" disabled={blocked} aria-disabled={busy || undefined} onClick={() => void start()}>Download ZIP</button>}
      </Explained>
      <form className="section" onSubmit={event => { event.preventDefault(); void start(folder); }}>
        <Explained id="datasets.export.folder">
          {control => <>
            <label className="field">
              <span className="field__label">New folder on the lab computer</span>
              <input {...control} className="field__input field__input--mono" value={folder} disabled={busy}
                aria-describedby={`${control["aria-describedby"]} ${folderHelp}`}
                onChange={event => setFolder(event.target.value)} maxLength={4096} />
            </label>
            <p className="field__help" id={folderHelp}>Enter the full path to a new folder inside an existing writable folder.</p>
          </>}
        </Explained>
        <Explained action="datasets.export.save">
          {control => <button {...control} type="submit" className="button" disabled={blocked || !folder.trim()} aria-disabled={busy || undefined}>Save to folder</button>}
        </Explained>
      </form>
      {busy && <Loading label="Preparing the export" />}
      {error != null && !needsConsent && <ErrorState error={error} />}
      {result && <p role="status">{result}</p>}
      <details onToggle={event => setExplain(event.currentTarget.open)}>
        <summary>About Parquet</summary>
        {explain && <ExplainPanel topic="parquet" />}
      </details>
      <RunTrainingByHand stage="export" />
    </section>
  );
}
