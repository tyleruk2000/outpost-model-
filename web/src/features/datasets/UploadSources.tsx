import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { ApiError, uploadFile } from "../../api/client";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { useLimits } from "../../api/limits";
import { formatBytes } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { type AddSource, ColumnField, columnFrom } from "./SourceFields";

import { TemporaryUploads, temporaryUploadsKey } from "./TemporaryUploads";

import { ArchiveUpload } from "./ArchiveUpload";

interface Transfer {
  key: number; name: string; percent: number; id?: string; error?: unknown;
}

export function UploadSources({ onAdd, onImportPending }: { onAdd: AddSource; onImportPending?: (pending: boolean) => void }) {
  const [files, setFiles] = useState<Transfer[]>([]);
  const removeHelp = useExplained("datasets.upload.remove", "action");
  const client = useQueryClient();
  // The server's limit on one file (`GET /api/limits`), so the page does not copy it (lab-ebu).
  const limits = useLimits();
  const fileLimit = limits.data?.datasets.upload_file_bytes;
  const sequence = useRef(0);
  const importing = useRef(new Set<number>());
  const pending = (key: number, value: boolean) => {
    if (value) importing.current.add(key); else importing.current.delete(key);
    onImportPending?.(importing.current.size > 0);
  };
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
      // Until the limit is read, the server's own check refuses a file over it.
      const tooBig = fileLimit !== undefined && file.size > fileLimit;
      const error = tooBig ? new ApiError({ status: 413, code: "upload_too_large", message: `This file exceeds the ${formatBytes(fileLimit)} upload limit.`,
        hint: "Split it into smaller files, or choose a folder source." }) : undefined;
      setFiles(current => [...current, { key, name: file.name, percent: 0, error }]);
      if (tooBig) continue;
      const controller = new AbortController();
      active.current.set(key, controller);
      void uploadFile(file, percent => update(key, { percent }), controller.signal)
        .then(receipt => { update(key, { id: receipt.id, name: receipt.name, percent: 100 }); void client.invalidateQueries({ queryKey: temporaryUploadsKey }); })
        .catch(error => { if (!controller.signal.aborted) update(key, { error }); })
        .finally(() => active.current.delete(key));
    }
  }
  const ordinary = files.filter(file => !/\.zip$/i.test(file.name));
  function add(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!ordinary.length || ordinary.some(file => !file.id)) return;
    const column = columnFrom(new FormData(event.currentTarget));
    for (const file of ordinary) if (file.id) onAdd({ type: "upload", id: file.id, ...column }, file.name);
    setFiles(current => current.filter(file => /\.zip$/i.test(file.name)));
  }
  return <div className="form-panel__form">
    <TemporaryUploads diagram list />
    <div className="source-drop" onDragOver={event => event.preventDefault()}
      onDrop={event => { event.preventDefault(); choose(event.dataTransfer.files); }}>
      <p>Choose files or drop files here.{fileLimit !== undefined && ` Each file can be up to ${formatBytes(fileLimit)}.`} For a ZIP, including a Notion Markdown &amp; CSV export, the lab shows its contents so you can select which files to add.</p>
      {limits.isPending && <Loading label="Reading the upload limit" />}
      {limits.isError && <ErrorState error={limits.error} retry={() => void limits.refetch()} />}
      <Explained id="datasets.upload.files">
        {control => <label className="field"><span className="field__label">Choose files</span>
          <input {...control} type="file" multiple onChange={event => { choose(event.target.files); event.target.value = ""; }} /></label>}
      </Explained>
    </div>
    {files.length > 0 && <ul className="source-files">{files.map(file => <li key={file.key}>
      <span>{file.name}</span>
      {file.error ? <ErrorState error={file.error} /> : file.id ? <span>Uploaded</span>
        : <progress aria-label={`Uploading ${file.name}`} value={file.percent} max={100} />}
      <button className="button button--small" type="button" aria-label={`Remove ${file.name}`}
        data-action="datasets.upload.remove" aria-describedby={removeHelp.control["aria-describedby"]} onClick={() => {
        active.current.get(file.key)?.abort();
        setFiles(current => current.filter(item => item.key !== file.key));
      }}>Remove</button>
      {file.id && /\.zip$/i.test(file.name) && <ArchiveUpload id={file.id} onAdd={onAdd} onPendingChange={value => pending(file.key, value)}
        onDone={() => setFiles(current => current.filter(item => item.key !== file.key))} />}
    </li>)}</ul>}
    {files.length > 0 && <ControlHelp {...removeHelp.help} />}
    {(!files.length || ordinary.length > 0) && <form onSubmit={add} className="form-panel__form"><ColumnField />
    <Explained action="datasets.upload.add">
      {control => <button {...control} className="button" disabled={!ordinary.length || ordinary.some(file => !file.id)}>Add source</button>}
    </Explained></form>}
  </div>;
}
