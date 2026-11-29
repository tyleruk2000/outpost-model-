import { type FormEvent, useEffect, useRef, useState } from "react";
import { ApiError, uploadFile } from "../../api/client";
import { ErrorState } from "../../components/StateViews";
import { type AddSource, ColumnField, columnFrom } from "./SourceFields";

interface Transfer {
  key: number; name: string; percent: number; id?: string; error?: unknown;
}

export function UploadSources({ onAdd }: { onAdd: AddSource }) {
  const [files, setFiles] = useState<Transfer[]>([]);
  const sequence = useRef(0);
  const active = useRef(new Map<number, AbortController>());
  useEffect(() => {
    const controllers = active.current;
    return () => { for (const controller of controllers.values()) controller.abort(); };
  }, []);
  const update = (key: number, patch: Partial<Transfer>) =>
    setFiles(current => current.map(item => item.key === key ? { ...item, ...patch } : item));
  function choose(selected: FileList | null) {
    for (const file of Array.from(selected ?? [])) {
      const key = sequence.current++;
      const tooBig = file.size > 50_000_000;
      const error = tooBig ? new ApiError({ status: 413, code: "upload_too_large", message: "This file exceeds the 50 MB upload limit.",
        hint: "Split it into smaller files, or choose a folder source." }) : undefined;
      setFiles(current => [...current, { key, name: file.name, percent: 0, error }]);
      if (tooBig) continue;
      const controller = new AbortController();
      active.current.set(key, controller);
      void uploadFile(file, percent => update(key, { percent }), controller.signal)
        .then(receipt => update(key, { id: receipt.id, name: receipt.name, percent: 100 }))
        .catch(error => { if (!controller.signal.aborted) update(key, { error }); })
        .finally(() => active.current.delete(key));
    }
  }
  function add(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!files.length || files.some(file => !file.id)) return;
    const column = columnFrom(new FormData(event.currentTarget));
    for (const file of files) if (file.id) onAdd({ type: "upload", id: file.id, ...column }, file.name);
    setFiles([]);
  }
  return <form className="form-panel__form" onSubmit={add}>
    <div className="source-drop" onDragOver={event => event.preventDefault()}
      onDrop={event => { event.preventDefault(); choose(event.dataTransfer.files); }}>
      <p>Drop files here to send them to the lab on this machine. Each file can be up to 50 MB.</p>
      <label className="field"><span className="field__label">Choose files</span>
        <input type="file" multiple onChange={event => { choose(event.target.files); event.target.value = ""; }} /></label>
    </div>
    {files.length > 0 && <ul className="source-files">{files.map(file => <li key={file.key}>
      <span>{file.name}</span>
      {file.error ? <ErrorState error={file.error} /> : file.id ? <span>Uploaded</span>
        : <progress aria-label={`Uploading ${file.name}`} value={file.percent} max={100} />}
      <button className="button button--small" type="button" aria-label={`Remove ${file.name}`} onClick={() => {
        active.current.get(file.key)?.abort();
        setFiles(current => current.filter(item => item.key !== file.key));
      }}>Remove</button>
    </li>)}</ul>}
    <ColumnField />
    <button className="button" disabled={!files.length || files.some(file => !file.id)}>Add source</button>
  </form>;
}
