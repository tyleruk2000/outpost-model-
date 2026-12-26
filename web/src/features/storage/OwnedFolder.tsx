import { useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { ConfirmDeletion, type DeletionPreview } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { formatBytes } from "../../components/format";
import type { LocationInfo } from "../../api/locationQueries";

/** What the lab keeps in its own folder on a location (locations._owned_preview). */
export type OwnedPreview = {
  id: string; name: string; folder: string; exists: boolean; files: number; bytes: number;
  collections: { name: string; files: number; bytes: number }[]; users: string[];
};

const COLLECTION_WORDS: Record<string, string> = {
  tokens: "token files (the numbered text training reads)",
  runs: "saved weights (checkpoints and snapshots)",
  downloads: "downloaded files",
};

type Shown = DeletionPreview & { owned: OwnedPreview };

/** Preview, then remove, the folder the lab made on a registered location, with the
 * lab's shared deletion question (components/ConfirmDeletion). The preview says exactly
 * what would go and what still uses it; removal sends back the totals the person saw,
 * and the server refuses if the folder changed since (locations.remove_owned). */
export function OwnedFolder({ location }: { location: LocationInfo }) {
  const client = useQueryClient();
  const base = `/api/storage/locations/${location.id}/owned`;

  async function load(): Promise<Shown> {
    const owned = await api.get<OwnedPreview>(base);
    return {
      owned, files: owned.files, bytes: owned.bytes, used_by: owned.users,
      items: owned.collections.map(item => ({ id: item.name, name: COLLECTION_WORDS[item.name] ?? item.name, files: item.files, bytes: item.bytes })),
    };
  }

  return <div className="owned-folder">
    <ConfirmDeletion
      level={4}
      title={`The lab folder on ${location.name}`}
      load={load}
      confirm={preview => api.post<{ files: number; bytes: number }>(`${base}/remove`, { files: preview.files, bytes: preview.bytes })}
      onDeleted={() => void client.invalidateQueries({ queryKey: ["storage"] })}
      emptyText="Nothing to remove."
      doneText={(_, result) => {
        const done = result as { files: number; bytes: number };
        return `Removed ${done.files.toLocaleString("en-GB")} files (${formatBytes(done.bytes)}) in the lab folder on ${location.name}. ${location.name} is still registered.`;
      }}
      describe={shown => {
        const owned = (shown as Shown).owned;
        return !owned.exists
          ? <p>The lab has not written anything here yet: there is no <code>{owned.folder}</code>.</p>
          : <>
            <p>Only this folder would be deleted: <code>{owned.folder}</code>. It holds{" "}
              <span className="num">{owned.files.toLocaleString("en-GB")}</span> files, <span className="num">{formatBytes(owned.bytes)}</span>.
              Everything else in <code>{location.path}</code> is left as it is and was not read.</p>
            {owned.users.length === 0 ? <p>No saved run or dataset uses this location now.</p> : null}
          </>;
      }}
      opener={(open, busy) => <Explained action="storage.locations.owned_preview">
        {control => <button {...control} type="button" className="button button--small" disabled={!location.connected || busy}
          onClick={open}>{`Preview removal of the lab folder on ${location.name}`}</button>}
      </Explained>}
      deleteButton={(remove, disabled) => <Explained action="storage.locations.owned_remove">
        {control => <button {...control} type="button" className="button button--small" disabled={disabled}
          onClick={remove}>{`Remove the lab folder on ${location.name}`}</button>}
      </Explained>}
    />
  </div>;
}
