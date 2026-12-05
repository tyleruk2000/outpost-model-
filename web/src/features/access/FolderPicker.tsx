import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";

/** Only submit a folder after its listing has arrived from the remote machine. */
export function FolderPicker({ roots, location, onReady }: { roots: string[]; location?: string; onReady: (ready: boolean) => void }) {
  const [root, setRoot] = useState(location ?? "");
  const [path, setPath] = useState(location ?? "");
  const currentFolder = useRef<HTMLParagraphElement>(null);
  const listing = useQuery({
    queryKey: ["browse", path],
    queryFn: ({ signal }) => api.get<{ path: string; folders: string[] }>(`/api/browse?path=${encodeURIComponent(path)}`, { signal }),
    enabled: !!path, retry: false, networkMode: "always",
  });
  const reading = listing.isPending || listing.isFetching;
  const valid = path && !reading && listing.isSuccess ? listing.data : undefined;
  const selected = valid?.path;
  useLayoutEffect(() => { onReady(!!selected); }, [onReady, selected]);
  useLayoutEffect(() => () => onReady(false), [onReady]);
  const parent = path.slice(0, path.lastIndexOf("/")) || "/";
  const relative = selected?.slice(root.length).replace(/^\//, "") || ".";
  function move(next: string) {
    // The next listing can remove the select or button that just had focus.
    currentFolder.current?.focus();
    setPath(next);
  }
  return <div className="shared-folder form-panel__form">
    {!location && <Explained id="access.folder.root">
      {control => <label className="field"><span className="field__label">Shared folder</span>
        <select {...control} className="field__input" required value={root} onChange={event => { setRoot(event.target.value); setPath(event.target.value); }}>
          <option value="">Choose a shared folder</option>
          {roots.map(folder => <option key={folder} value={folder}>{folder}</option>)}
        </select></label>}
    </Explained>}
    <p className="field__help">Choose where the documents live on the computer running the lab.</p>
    {path && <p ref={currentFolder} tabIndex={-1}>Current folder <strong>{selected ?? path}</strong></p>}
    {path && reading && <p role="status">Reading folders…</p>}
    {!reading && listing.isError && <ErrorState error={listing.error} retry={() => {
      currentFolder.current?.focus();
      void listing.refetch();
    }} />}
    {valid && (valid.folders.length ? <Explained id="access.folder.subfolder">
      {control => <label className="field"><span className="field__label">Subfolder</span>
        <select {...control} className="field__input" value="" onChange={event => { if (event.target.value) move(event.target.value); }}>
          <option value="">Stay in this folder</option>
          {valid.folders.map(folder => <option key={folder} value={folder}>{folder.slice(folder.lastIndexOf("/") + 1)}</option>)}
        </select></label>}
    </Explained> : <p>This folder has no subfolders.</p>)}
    {path && path !== root && <button type="button" className="button" data-no-explain="navigation" onClick={() => move(parent)}>Up one folder</button>}
    <input type="hidden" name="path" value={selected ? (location ? relative : selected) : ""} />
  </div>;
}
