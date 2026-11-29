import { useQuery } from "@tanstack/react-query";
import { type FormEvent, useId, useState } from "react";
import { HubSource } from "./HubSource";
import { RemoteSource } from "./RemoteSource";
import { UploadSources } from "./UploadSources";
import { defaultSourceQuery } from "./queries";

import { type AddSource, ColumnField, SourceField, columnFrom } from "./SourceFields";

const sourceNames = {
  folder: "Folder", sample: "Built-in sample", text: "Paste text", upload: "Upload files",
  url: "Web address", public: "Public text", site: "Website pages", outpost: "Outpost library",
  zim: "ZIM archive", export: "Exported dataset",
};
type Kind = keyof typeof sourceNames;
type LocalKind = Exclude<Kind, "upload" | "url" | "public">;

function FolderFields({ extensions, setExtensions }: { extensions: string[]; setExtensions: (next: string[]) => void }) {
  const suggestion = useQuery(defaultSourceQuery);
  const [typed, setTyped] = useState<string | null>(null);
  const [extra, setExtra] = useState("");
  const note = useId();
  const path = typed ?? suggestion.data?.path ?? "";
  const normalised = "." + extra.trim().replace(/^\./, "").toLowerCase();
  const canAdd = /^\.[a-z0-9_+-]{1,16}$/.test(normalised) && !extensions.includes(normalised);
  const addExtension = () => { if (canAdd) { setExtensions([...extensions, normalised]); setExtra(""); } };
  return <>
    <SourceField label="Folder" name="path" required value={path} onChange={event => setTyped(event.target.value)}
      aria-describedby={note} spellCheck={false} />
    <p id={note} className="field__help">
      {suggestion.isPending && "Looking for the Outpost guides… "}
      {suggestion.isError && `The lab could not suggest a folder (${suggestion.error.message}). Type a folder path. `}
      {suggestion.data?.exists === false && path === suggestion.data.path &&
        "To use the suggested folder, clone Outpost beside this repository. You can also choose another folder. "}
      The lab reads Markdown, plain text, HTML, PDF, EPUB, DOCX, ODT, Org, reStructuredText, TeX, CSV and JSON lines under this folder.
    </p>
    <label className="field"><span className="field__label">Extra extension</span>
      <input className="field__input" value={extra} placeholder=".py" onChange={event => setExtra(event.target.value)}
        onKeyDown={event => { if (event.key === "Enter") { event.preventDefault(); addExtension(); } }} />
    </label>
    <div className="source-chips">
      <button className="button button--small" type="button" disabled={!canAdd} onClick={addExtension}>Add extension</button>
      {extensions.map(ext => <button key={ext} type="button" className="button button--small" aria-label={`Remove ${ext}`}
        onClick={() => setExtensions(extensions.filter(item => item !== ext))}>{ext} ×</button>)}
    </div>
    <ColumnField />
  </>;
}

function LocalSource({ kind, onAdd }: { kind: LocalKind; onAdd: AddSource }) {
  const [extensions, setExtensions] = useState<string[]>([]);
  const [selection, setSelection] = useState("article_count");
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const field = (key: string) => String(form.get(key) ?? "").trim();
    const path = field("path");
    // HTML's required check accepts spaces. Reject a blank title, path or passage here.
    for (const control of event.currentTarget.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("input[required], textarea[required]")) {
      if (!control.value.trim()) { control.setCustomValidity("Enter a value."); control.reportValidity(); return; }
    }
    switch (kind) {
      case "folder":
        onAdd({ type: kind, path, ...(extensions.length ? { extensions } : {}), ...columnFrom(form) }, path);
        break;
      case "sample":
        onAdd({ type: kind }, sourceNames.sample);
        break;
      case "text":
        onAdd({ type: kind, title: field("title"), text: String(form.get("text")) }, field("title"));
        break;
      case "outpost":
        onAdd({ type: kind, path, ...(field("notes") ? { notes_export: field("notes") } : {}) }, path);
        break;
      case "export":
        onAdd({ type: kind, path }, path);
        break;
      case "site":
        onAdd({ type: kind, start_url: field("address"), same_host_only: true, path_prefix: field("prefix"), max_pages: Number(field("pages")) }, field("address"));
        break;
      case "zim": {
        const choice = selection === "titles" ? { titles: field("titles").split(/\r?\n/).map(line => line.trim()).filter(Boolean) }
          : selection === "title_prefix" ? { title_prefix: field("prefix") } : { article_count: Number(field("count")) };
        onAdd({ type: kind, path, ...choice }, path);
        break;
      }
    }
  };
  return <form className="form-panel__form" onSubmit={submit} onInput={event => {
    const input = event.target;
    if (input instanceof HTMLInputElement || input instanceof HTMLTextAreaElement) input.setCustomValidity("");
  }}>
    {kind === "folder" && <FolderFields extensions={extensions} setExtensions={setExtensions} />}
    {kind === "sample" && <p>The built-in sample is already on this machine.</p>}
    {kind === "text" && <>
      <SourceField label="Title" name="title" required maxLength={200} />
      <label className="field"><span className="field__label">Text</span>
        <textarea className="field__input" name="text" rows={5} required /></label>
    </>}
    {kind === "site" && <>
      <SourceField label="Starting web address" type="url" name="address" required maxLength={2000} />
      <SourceField label="Path prefix" name="prefix" required defaultValue="/" maxLength={2000} />
      <SourceField label="Maximum pages" name="pages" type="number" defaultValue={200} min={1} max={2000} required />
      <p className="field__help">Make dataset reads the site's robots rules and requests linked pages on the same host under this path.
        Check the site's terms and copyright before you start.</p>
    </>}
    {kind === "outpost" && <>
      <SourceField label="Outpost data folder" name="path" required />
      <SourceField label="Notes export inside the folder (optional)" name="notes" />
      <p className="field__help">The lab reads the books, documents, saved pages and exported notes on disk.</p>
    </>}
    {kind === "export" && <SourceField label="Exported dataset folder" name="path" required />}
    {kind === "zim" && <>
      <SourceField label="ZIM archive path" name="path" required />
      <label className="field"><span className="field__label">Choose articles by</span>
        <select className="field__input" value={selection} onChange={event => setSelection(event.target.value)}>
          <option value="article_count">Article count</option><option value="title_prefix">Title prefix</option>
          <option value="titles">List of titles</option>
        </select>
      </label>
      {selection === "article_count" && <SourceField label="Article count" name="count" type="number" defaultValue={100} min={1} max={2000} required />}
      {selection === "title_prefix" && <SourceField label="Title prefix" name="prefix" maxLength={512} required />}
      {selection === "titles" && <label className="field"><span className="field__label">Article titles, one per line</span>
        <textarea className="field__input" name="titles" rows={4} required /></label>}
      <p className="field__help">The lab reads the selected articles using zimdump from a local installation of zim-tools.</p>
    </>}
    <button className="button" type="submit">Add source</button>
  </form>;
}

export function Sources({ onAdd }: { onAdd: AddSource }) {
  const [hub, setHub] = useState(false);
  const [kind, setKind] = useState<Kind>("folder");
  const group = useId();
  return <div className="form-panel__form">
    <div className="source-chips" role="tablist" aria-label="Add text from">
      {["Files, text and websites", "From Hugging Face"].map((label, index) => {
        const selected = hub === Boolean(index);
        return <button key={label} id={group + "-tab-" + index} className={selected ? "button button--primary" : "button"}
          aria-controls={group + "-panel-" + index} role="tab" type="button" aria-selected={selected}
          tabIndex={selected ? 0 : -1} onClick={() => setHub(Boolean(index))}
          onKeyDown={event => {
            if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
            event.preventDefault();
            const next = event.key === "Home" ? false : event.key === "End" ? true : !hub;
            setHub(next);
            document.getElementById(group + "-tab-" + Number(next))?.focus();
          }}>{label}</button>;
      })}
    </div>
    <div role="tabpanel" id={group + "-panel-1"} aria-labelledby={group + "-tab-1"} hidden={!hub}>
      {hub && <HubSource onAdd={onAdd} />}
    </div>
    <div role="tabpanel" id={group + "-panel-0"} aria-labelledby={group + "-tab-0"} hidden={hub}>
      {!hub && <div className="form-panel__form">
      <label className="field"><span className="field__label">Source type</span>
        <select className="field__input" value={kind} onChange={event => setKind(event.target.value as Kind)}>
          {Object.entries(sourceNames).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
      </label>
      {kind === "url" || kind === "public" ? <RemoteSource key={kind} kind={kind} onAdd={onAdd} />
        : kind === "upload" ? <UploadSources onAdd={onAdd} /> : <LocalSource key={kind} kind={kind} onAdd={onAdd} />}
      </div>}
    </div>
  </div>;
}
