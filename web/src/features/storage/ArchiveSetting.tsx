import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import type { LabSettings, StorageInfo } from "../../api/types";
import { formatBytes } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { storageKey } from "./queries";

export function ArchiveSetting({ archive }: { archive: StorageInfo["archive"] }) {
  const client = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const path = draft ?? archive?.path ?? "";
  const save = useMutation({
    mutationFn: (folder: string | null) => api.put<LabSettings>("/api/settings", { archive_dir: folder }),
    onSuccess: async (settings) => {
      client.setQueryData(["settings"], settings);
      await Promise.all([client.invalidateQueries({ queryKey: storageKey }), client.invalidateQueries({ queryKey: ["runs"] })]);
    },
  });
  useEffect(() => {
    // A refetch can finish before React displays the new inventory. Keep the
    // draft until the saved path is visible, so Save never disables mid-focus.
    if (!save.isSuccess || (archive?.path ?? null) !== (save.data.archive_dir ?? null)) return;
    setDraft(null);
    if (save.variables === null) input.current?.focus();
  }, [archive?.path, save.isSuccess, save.data, save.variables]);
  return <section className="section storage-card" aria-labelledby="storage-archive">
    <h2 className="section__title" id="storage-archive">Archive location</h2>
    <p>Choose an existing, writable folder outside the lab’s data folder. A mounted drive or network share must support renaming a folder only when its destination is free. The lab checks this and writes a marker so it can recognise the archive when you reconnect it.</p>
    <p className="section__note">Archiving moves the saved steps of a locally stored run after training. A shared drive can take longer to copy or open saved steps.</p>
    <form className="storage-form" onSubmit={(event) => {
      event.preventDefault();
      if (path.trim() && !save.isPending) save.mutate(path);
    }}>
      <Explained id="storage.archive.folder">
        {control => <label className="field">
          <span className="field__label">Archive folder</span>
          <input {...control} ref={input} className="field__input field__input--mono" value={path} onChange={(event) => { setDraft(event.target.value); save.reset(); }} readOnly={save.isPending} />
        </label>}
      </Explained>
      <div className="storage-actions">
        <Explained action="storage.archive.save">
          {control => <button className="button" {...control} disabled={!path.trim()} aria-disabled={save.isPending || undefined} type="submit">Save archive folder</button>}
        </Explained>
        {archive && <Explained action="storage.archive.clear">
          {control => <button className="button" type="button" {...control} aria-disabled={save.isPending || undefined} onClick={() => { if (!save.isPending) save.mutate(null); }}>Clear archive folder</button>}
        </Explained>}
      </div>
    </form>
    <div role="status">
      {save.isPending ? "Saving archive folder…" : archive ? <>
        <strong>{archive.connected ? "Archive connected" : "Archive not connected"}</strong>{" · "}<code>{archive.path}</code>
        {archive.connected && archive.free_bytes !== null && <> · <span className="num">{formatBytes(archive.free_bytes)} free</span></>}
        {!archive.connected && <p>Reconnect the drive with the original marker, then refresh storage.</p>}
      </> : "No archive folder set."}
    </div>
    {save.isError && <ErrorState error={save.error} />}
  </section>;
}
