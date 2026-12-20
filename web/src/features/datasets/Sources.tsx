import { useQuery } from "@tanstack/react-query";
import { type FormEvent, useDeferredValue, useEffect, useId, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { type CountLimit, type TextLimit, useLimits } from "../../api/limits";
import { systemQuery } from "../../api/queries";
import { ContextHelp } from "../../components/ContextHelp";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { describedBy } from "../../components/GenerationSettings";
import { ErrorState, Loading } from "../../components/StateViews";
import { measuredProblem, measureText, TextLimitNote, textLimitProblem } from "../../components/TextLimitNote";
import { FolderPicker } from "../access/FolderPicker";
import { OutpostMcpSource } from "./OutpostMcpSource";
import { HubSource } from "./HubSource";
import { RemoteSource } from "./RemoteSource";
import { UploadSources } from "./UploadSources";
import { locationsQuery } from "../storage/locations";
import { defaultSourceQuery } from "./queries";

import { type AddSource, type SourcePickerProps, ColumnField, columnFrom } from "./SourceFields";

const sourceNames = {
  folder: "Folder", sample: "Built-in sample", text: "Paste text", upload: "Upload files or ZIP",
  url: "Web address", public: "Public text", site: "Website pages", outpost: "Outpost library",
  zim: "ZIM archive", export: "Exported dataset",
};
type Kind = keyof typeof sourceNames;
/** The kinds grouped by where the text is now, as Source type lists them (lab-12e item 8). */
const sourceGroups: [string, Kind[]][] = [
  ["On this computer", ["folder", "upload", "text", "sample", "export", "zim"]],
  ["From Outpost", ["outpost"]],
  ["From the web", ["url", "public", "site"]],
];
type LocalKind = Exclude<Kind, "upload" | "url" | "public">;

function FolderFields({ network, roots, extensions, setExtensions, onReady }: {
  network: boolean; roots: string[]; extensions: string[]; setExtensions: (next: string[]) => void; onReady: (ready: boolean) => void;
}) {
  const suggestion = useQuery({ ...defaultSourceQuery, enabled: !network });
  const locations = useQuery(locationsQuery);
  const [location, setLocation] = useState("");
  const [typed, setTyped] = useState<string | null>(null);
  const [extra, setExtra] = useState("");
  const note = useId();
  const path = typed ?? (location ? "" : suggestion.data?.path ?? "");
  const locationPath = locations.data?.locations.find(item => item.id === location)?.path;
  const normalised = "." + extra.trim().replace(/^\./, "").toLowerCase();
  const canAdd = /^\.[a-z0-9_+-]{1,16}$/.test(normalised) && !extensions.includes(normalised);
  const removeExtension = useExplained("datasets.source.remove_extension", "action");
  const addExtension = () => { if (canAdd) { setExtensions([...extensions, normalised]); setExtra(""); } };
  const [column, setColumn] = useState("");
  const inside = [
    ...(extensions.length ? [`${formatCount(extensions.length)} extra file ${extensions.length === 1 ? "type" : "types"}`] : []),
    ...(column ? [`column “${column}”`] : []),
    ...(extra.trim() ? [`“${extra.trim()}” typed, not added`] : []),
  ];
  return <>
    <Explained id="datasets.source.location">
      {control => <label className="field"><span className="field__label">Source location</span>
        <select {...control} className="field__input" value={location} name="location_id"
          onChange={event => { setLocation(event.target.value); setTyped(null); }}>
          <option value="">Folder on this machine</option>
          {locations.data?.locations.filter(item => item.id !== "local").map(item =>
            <option key={item.id} value={item.id} disabled={!item.connected}>{item.name}{item.connected ? "" : " (disconnected)"}</option>)}
        </select>
      </label>}
    </Explained>
    {locations.isPending && <p role="status">Reading registered locations…</p>}
    {locations.isError && <div><p className="field__help">Could not read registered locations.</p>
      <Explained action="datasets.source.retry_locations">
        {control => <button {...control} type="button" className="button" onClick={() => void locations.refetch()}>Try locations again</button>}
      </Explained></div>}
    {location && <>
      <Explained id="datasets.source.storage_mode">
        {control => <label className="field"><span className="field__label">Original files</span>
          <select {...control} name="storage_mode" className="field__input"><option value="in_place">Read in place</option>
            <option value="copy">Copy into the lab</option></select></label>}
      </Explained>
      <p className="field__help">Read in place leaves your files on this drive. The originals must stay connected whenever the lab uses this dataset.
        Copy into the lab keeps a separate copy of each selected file so you can unplug the drive.</p>
      <details><summary>What will training read?</summary><p>For a linked folder containing plain text without cleaning, the lab reads the original files to make token IDs.
        For cleaned, structured or mixed sources, it reads the passages it prepared in the lab data folder.
        Training reads those token IDs. Choose their location when starting the run.</p></details>
    </>}
    {network ? (!location || locationPath ? <FolderPicker key={`${location}:${locationPath ?? ""}`} onReady={onReady} roots={roots} location={locationPath} />
      : <p role="status">Choose a connected source location.</p>) :
    location ? <Explained id="datasets.source.folder_in_location">
      {control => <label className="field"><span className="field__label">Folder within the location</span>
        <input {...control} className="field__input" name="path" required value={path} onChange={event => setTyped(event.target.value)}
          aria-describedby={`${control["aria-describedby"]} ${note}`} spellCheck={false} /></label>}
    </Explained> : <Explained id="datasets.source.folder">
      {control => <label className="field"><span className="field__label">Folder</span>
        <input {...control} className="field__input" name="path" required value={path} onChange={event => setTyped(event.target.value)}
          aria-describedby={`${control["aria-describedby"]} ${note}`} spellCheck={false} /></label>}
    </Explained>}
    <p id={note} className="field__help">
      {network
        ? "Choose a shared folder on the computer running Model lab. "
        : !location && "Enter a folder path on the computer running Model lab. "}
      {!network && location && "Enter a relative path such as books, or a dot for the whole location. "}
      {!network && suggestion.isPending && "Looking for the Outpost guides… "}
      {!network && suggestion.isError && `The lab could not suggest a folder (${suggestion.error.message}). Type a folder path. `}
      {!network && suggestion.data?.exists === false && path === suggestion.data.path &&
        "To use the suggested folder, clone Outpost beside this repository. You can also choose another folder. "}
      The lab reads Markdown, plain text, HTML, PDF, EPUB, DOCX, ODT, Org, reStructuredText, TeX, and the tables CSV, JSON lines, JSON and Parquet under this folder.
    </p>
    {/* Optional depth (lab-12e item 8): most folders need neither, so they wait one step away. */}
    {/* Closed, the summary still names what is set inside: added types, a column, a type typed but not added. */}
    <details className="source-more" onInput={event => {
      const input = event.target;
      if (input instanceof HTMLInputElement && input.name === "column") setColumn(input.value.trim());
    }}>
      <summary>More file types and a table column{inside.length > 0 && ` (${inside.join("; ")})`}</summary>
      <div className="form-panel__form">
    <Explained id="datasets.source.extension">
      {control => <label className="field"><span className="field__label">Extra extension</span>
        <input {...control} className="field__input" value={extra} placeholder=".py" onChange={event => setExtra(event.target.value)}
          onKeyDown={event => { if (event.key === "Enter") { event.preventDefault(); addExtension(); } }} />
      </label>}
    </Explained>
    <Explained action="datasets.source.add_extension">
      {control => <button {...control} className="button button--small" type="button" disabled={!canAdd} onClick={addExtension}>Add extension</button>}
    </Explained>
    {extensions.length > 0 && <div className="source-chips">
      {extensions.map(ext => <button key={ext} type="button" className="button button--small" aria-label={`Remove ${ext}`}
        data-action="datasets.source.remove_extension" aria-describedby={removeExtension.control["aria-describedby"]}
        onClick={() => setExtensions(extensions.filter(item => item !== ext))}>{ext} ×</button>)}
    </div>}
    {extensions.length > 0 && <ControlHelp {...removeExtension.help} />}
    <ColumnField />
      </div>
    </details>
  </>;
}

/** The ZIM titles the form sends: one per line, trimmed, blank lines left out. */
const titleLines = (text: string) => text.split(/\r?\n/).map(line => line.trim()).filter(Boolean);

/** Why the server would refuse these titles, or null when it takes them. */
function titlesProblem(titles: string[], count: CountLimit, limit: TextLimit): string | null {
  for (const [index, title] of titles.entries()) {
    const problem = textLimitProblem(title, limit);
    if (problem) return `Title ${formatCount(index + 1)}: ${problem}`;
  }
  const extra = titles.length - count.maximum;
  return extra > 0 ? `Remove ${formatCount(extra)} ${extra === 1 ? "title" : "titles"}: the server takes up to ${formatCount(count.maximum)}.` : null;
}

type Typed = { title: string; text: string; prefix: string; titles: string };

function LocalSource({ kind, onAdd }: { kind: LocalKind; onAdd: AddSource }) {
  const pastedTitleId = useId();
  const pastedTextId = useId();
  const limitIds = { title: useId(), text: useId(), count: useId(), prefix: useId(), titles: useId() };
  const fieldIds = { count: useId(), prefix: useId(), titles: useId() };
  const needsMode = kind === "folder" || kind === "outpost" || kind === "export";
  const system = useQuery({ ...systemQuery, enabled: needsMode });
  // The server's limits on pasted text and ZIM selections (`GET /api/limits`).
  const needsLimits = kind === "text" || kind === "zim";
  const limits = useLimits();
  const [folderReady, setFolderReady] = useState(false);
  const [extensions, setExtensions] = useState<string[]>([]);
  const [selection, setSelection] = useState("article_count");
  const [typed, setTyped] = useState<Typed>({ title: "", text: "", prefix: "", titles: "" });
  // Pasted text can be 50 MB, and measuring it takes time in proportion (lab-ebu). It is
  // measured once per change, not when another field changes, and in a deferred render,
  // so a keystroke shows at once and the count follows.
  const pastedLimit = limits.data?.text.pasted_text;
  const pastedText = useDeferredValue(typed.text);
  const pasted = useMemo(() => kind === "text" && pastedLimit ? measureText(pastedText, pastedLimit) : null,
    [kind, pastedText, pastedLimit]);
  if (needsMode && system.isPending) return <Loading label="Reading the server mode" />;
  if (needsMode && (system.isError || typeof system.data?.network !== "boolean")) {
    return <ErrorState error={system.error ?? new Error("The server did not report its network mode.")} retry={() => void system.refetch()} />;
  }
  if (needsLimits && limits.isPending) return <Loading label="Reading the server's limits" />;
  if (needsLimits && limits.isError) return <ErrorState error={limits.error} retry={() => void limits.refetch()} />;
  const textLimits = limits.data?.text;
  const zimCount = limits.data?.datasets.zim_article_count;
  const zimTitles = limits.data?.datasets.zim_title_count;
  const typing = (key: keyof Typed) => ({ value: typed[key],
    onChange: (event: { target: { value: string } }) => setTyped(current => ({ ...current, [key]: event.target.value })) });
  // What the server would refuse, counted as it counts, field by field.
  const titles = titleLines(typed.titles);
  const problems = {
    title: textLimits ? textLimitProblem(typed.title.trim(), textLimits.pasted_title) : null,
    text: pasted && pastedLimit ? measuredProblem(pasted, pastedLimit) : null,
    prefix: textLimits ? textLimitProblem(typed.prefix.trim(), textLimits.zim_title) : null,
    titles: textLimits && zimTitles ? titlesProblem(titles, zimTitles, textLimits.zim_title) : null,
  };
  const usesPicker = needsMode && system.data?.network === true;
  const roots = system.data?.roots ?? [];
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const field = (key: string) => String(form.get(key) ?? "").trim();
    const path = usesPicker ? String(form.get("path") ?? "") : field("path");
    // HTML's required check accepts spaces. Reject a blank title, path or passage here.
    for (const control of event.currentTarget.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("input[required], textarea[required]")) {
      if (!control.value.trim()) { control.setCustomValidity("Enter a value."); control.reportValidity(); return; }
    }
    if (needsMode && (!path || (usesPicker && !folderReady))) return;
    // Over a server limit: the note under the field says by how much; add nothing.
    const invalid = event.currentTarget.querySelector<HTMLElement>("[aria-invalid='true']");
    if (invalid) { invalid.focus(); return; }
    // Text changed since its deferred count: measure what will be sent before adding it.
    if (kind === "text" && pastedLimit && pastedText !== typed.text && textLimitProblem(typed.text, pastedLimit)) {
      event.currentTarget.querySelector<HTMLElement>("textarea[name='text']")?.focus();
      return;
    }
    switch (kind) {
      case "folder":
        onAdd({ type: kind, path, ...(field("location_id") ? { location_id: field("location_id"),
          storage_mode: field("storage_mode") === "copy" ? "copy" : "in_place" } as const : {}), ...(extensions.length ? { extensions } : {}), ...columnFrom(form) }, path);
        break;
      case "sample":
        onAdd({ type: kind }, sourceNames.sample);
        break;
      case "text":
        onAdd({ type: kind, title: typed.title.trim(), text: typed.text }, typed.title.trim());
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
        const choice = selection === "titles" ? { titles }
          : selection === "title_prefix" ? { title_prefix: typed.prefix.trim() } : { article_count: Number(field("count")) };
        onAdd({ type: kind, path, ...choice }, path);
        break;
      }
    }
  };
  return <form className="form-panel__form" onSubmit={submit} onInput={event => {
    const input = event.target;
    if (input instanceof HTMLInputElement || input instanceof HTMLTextAreaElement) input.setCustomValidity("");
  }}>
    {kind === "folder" && <FolderFields network={usesPicker} roots={roots} onReady={setFolderReady} extensions={extensions} setExtensions={setExtensions} />}
    {kind === "sample" && <p>The built-in sample is already on this machine, so nothing is downloaded. It is a short
      plain-English guide to being ready for emergencies at home: water, food, floods, first aid and similar sections.
      Once it is made into a dataset, its Overview shows the exact number of characters and where they were split.</p>}
    {kind === "text" && <>
      <Explained id="datasets.source.title">
        {control => <div className="field"><span className="field__label"><label htmlFor={pastedTitleId}>Title</label> (required)</span>
          <input {...control} id={pastedTitleId} className="field__input" name="title" required {...typing("title")}
            aria-invalid={problems.title !== null || undefined} aria-describedby={describedBy(control, textLimits && limitIds.title)} />
          {textLimits && <TextLimitNote id={limitIds.title} text={typed.title.trim()} limit={textLimits.pasted_title} />}</div>}
      </Explained>
      <Explained id="datasets.source.text">
        {control => <div className="field"><span className="field__label"><label htmlFor={pastedTextId}>Text</label> (required)</span>
          <textarea {...control} id={pastedTextId} className="field__input" name="text" rows={5} required {...typing("text")}
            aria-invalid={problems.text !== null || undefined} aria-describedby={describedBy(control, pastedLimit && limitIds.text)} />
          {pastedLimit && pasted && <TextLimitNote id={limitIds.text} measured={pasted} limit={pastedLimit} />}</div>}
      </Explained>
    </>}
    {kind === "site" && <>
      <Explained id="datasets.source.start_url">
        {control => <label className="field"><span className="field__label">Starting web address</span>
          <input {...control} className="field__input" type="url" name="address" required maxLength={2000} /></label>}
      </Explained>
      <Explained id="datasets.source.path_prefix">
        {control => <label className="field"><span className="field__label">Path prefix</span>
          <input {...control} className="field__input" name="prefix" required defaultValue="/" maxLength={2000} /></label>}
      </Explained>
      <Explained id="datasets.source.max_pages">
        {control => <label className="field"><span className="field__label">Maximum pages</span>
          <input {...control} className="field__input" name="pages" type="number" defaultValue={200} min={1} max={2000} required /></label>}
      </Explained>
      <p className="field__help">Make dataset reads the site's robots rules and requests linked pages on the same host under this path.
        Check the site's terms and copyright before you start.</p>
    </>}
    {kind === "outpost" && <>
      {usesPicker ? <FolderPicker onReady={setFolderReady} roots={roots} /> : <Explained id="datasets.source.outpost_folder">
        {control => <label className="field"><span className="field__label">Outpost data folder</span>
          <input {...control} className="field__input" name="path" required /></label>}
      </Explained>}
      <Explained id="datasets.source.outpost_notes">
        {control => <label className="field"><span className="field__label">Notes export inside the folder (optional)</span>
          <input {...control} className="field__input" name="notes" /></label>}
      </Explained>
      <p className="field__help">Choose the Outpost data folder on the computer running Model lab. The lab reads the books, documents, saved pages and exported notes on disk.</p>
    </>}
    {kind === "export" && <>
      {usesPicker ? <FolderPicker onReady={setFolderReady} roots={roots} /> : <Explained id="datasets.source.export_folder">
        {control => <label className="field"><span className="field__label">Exported dataset folder</span>
          <input {...control} className="field__input" name="path" required /></label>}
      </Explained>}
      <p className="field__help">Choose an unpacked Model lab dataset export on the lab computer. It brings its prepared Train and Validation splits with it.</p>
    </>}
    {kind === "zim" && <>
      <Explained id="datasets.source.zim_path">
        {control => <label className="field"><span className="field__label">ZIM archive path</span>
          <input {...control} className="field__input" name="path" required /></label>}
      </Explained>
      <Explained id="datasets.source.zim_selection">
        {control => <label className="field"><span className="field__label">Choose articles by</span>
          <select {...control} className="field__input" value={selection} onChange={event => setSelection(event.target.value)}>
            <option value="article_count">Article count</option><option value="title_prefix">Title prefix</option>
            <option value="titles">List of titles</option>
          </select>
        </label>}
      </Explained>
      {selection === "article_count" && <Explained id="datasets.source.zim_count">
        {control => <div className="field"><label className="field__label" htmlFor={fieldIds.count}>Article count</label>
          <input {...control} id={fieldIds.count} className="field__input" name="count" type="number" required
            defaultValue={zimCount?.suggested ?? undefined} min={zimCount?.minimum} max={zimCount?.maximum}
            aria-describedby={describedBy(control, zimCount && limitIds.count)} />
          {zimCount && <span className="field__help" id={limitIds.count}>{formatCount(zimCount.minimum)} to {formatCount(zimCount.maximum)} articles.</span>}</div>}
      </Explained>}
      {selection === "title_prefix" && <Explained id="datasets.source.zim_prefix">
        {control => <div className="field"><label className="field__label" htmlFor={fieldIds.prefix}>Title prefix</label>
          <input {...control} id={fieldIds.prefix} className="field__input" name="prefix" required {...typing("prefix")}
            aria-invalid={problems.prefix !== null || undefined} aria-describedby={describedBy(control, textLimits && limitIds.prefix)} />
          {textLimits && <TextLimitNote id={limitIds.prefix} text={typed.prefix.trim()} limit={textLimits.zim_title} />}</div>}
      </Explained>}
      {selection === "titles" && <Explained id="datasets.source.zim_titles">
        {control => <div className="field"><label className="field__label" htmlFor={fieldIds.titles}>Article titles, one per line</label>
          <textarea {...control} id={fieldIds.titles} className="field__input" name="titles" rows={4} required {...typing("titles")}
            aria-invalid={problems.titles !== null || undefined} aria-describedby={describedBy(control, zimTitles && limitIds.titles)} />
          {textLimits && zimTitles && <span className="field__help" id={limitIds.titles} role={problems.titles ? "alert" : undefined}>
            {`${formatCount(titles.length)} of ${formatCount(zimTitles.maximum)} titles, each up to ${formatCount(textLimits.zim_title.characters ?? 0)} characters`}
            {problems.titles ? `. ${problems.titles}` : ""}</span>}</div>}
      </Explained>}
      <p className="field__help">The archive and zimdump (from zim-tools) must be on the computer running Model lab. The lab reads only the selection above.</p>
    </>}
    <Explained action="datasets.source.add_local">
      {control => <button {...control} className="button" type="submit" disabled={usesPicker && !folderReady}>Add source</button>}
    </Explained>
  </form>;
}

function OutpostSource({ onAdd, addedPassages }: SourcePickerProps) {
  const [mode, setMode] = useState("address");
  return <>
    <Explained id="datasets.source.outpost_mode">
      {control => <label className="field"><span className="field__label">Outpost source</span>
        <select {...control} className="field__input" value={mode} onChange={event => setMode(event.target.value)}>
          <option value="address">Connect by address</option>
          <option value="folder">Read a local folder</option>
        </select>
      </label>}
    </Explained>
    {mode === "address" ? <>
      <p className="field__help">Outpost must be running and its library tools must be reachable from the lab computer. Once you add a passage, the build uses its saved copy.</p>
      <OutpostMcpSource onAdd={onAdd} addedPassages={addedPassages} />
    </> : <LocalSource kind="outpost" onAdd={onAdd} />}
  </>;
}

export function Sources({ onAdd, addedPassages, onImportPending, showUploads = 0, startWithSample = false }: SourcePickerProps) {
  const [hub, setHub] = useState(false);
  const [kind, setKind] = useState<Kind>(showUploads ? "upload" : startWithSample ? "sample" : "folder");
  const group = useId();
  const picker = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!showUploads) return;
    setHub(false);
    setKind("upload");
  }, [showUploads]);
  const focusedRequest = useRef(0);
  useEffect(() => {
    if (showUploads > focusedRequest.current && !hub && kind === "upload") {
      focusedRequest.current = showUploads;
      picker.current?.querySelector<HTMLInputElement>('input[type="file"]')?.focus();
    }
  }, [showUploads, hub, kind]);
  return <div className="form-panel__form" ref={picker}>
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
      {hub && <>
        <p className="field__help">Use this for a dataset on Hugging Face. The lab computer needs access to the Hub to look up the dataset and fetch its selected rows.</p>
        <HubSource onAdd={onAdd} />
      </>}
    </div>
    <div role="tabpanel" id={group + "-panel-0"} aria-labelledby={group + "-tab-0"} hidden={hub}>
      {!hub && <div className="form-panel__form">
      <Explained id="datasets.source.type">
        {control => <label className="field"><span className="field__label">Source type</span>
          <select {...control} className="field__input" value={kind} onChange={event => setKind(event.target.value as Kind)}>
            {sourceGroups.map(([group, kinds]) => <optgroup key={group} label={group}>
              {kinds.map(value => <option key={value} value={value}>{sourceNames[value]}</option>)}
            </optgroup>)}
          </select>
        </label>}
      </Explained>
      <div className="context-help-row">
        <p className="field__help">Not sure which to choose?</p>
        <ContextHelp term="choosing a source">
          <p>Use Folder for files the lab computer can read. Some folders stay linked, so keep the originals accessible. Use Upload files or ZIP to send files from this device, or Paste text for a short excerpt.</p>
          <p>Use Exported dataset to bring back prepared splits. Use web sources for material the lab needs to fetch.</p>
          <Link to="/guides/data-pipeline#1-sources">Read how the lab reads sources</Link>
        </ContextHelp>
      </div>
      {kind === "url" || kind === "public" ? <>
        {kind === "url" && <p className="field__help">Use a direct web address for one file. Check download size contacts the host from the lab computer.</p>}
        <RemoteSource key={kind} kind={kind} onAdd={onAdd} />
      </>
        : kind === "outpost" ? <OutpostSource onAdd={onAdd} addedPassages={addedPassages} />
        : kind === "upload" ? <>
          <p className="field__help">Choosing files sends copies from the device running this browser to the lab computer.</p>
          <UploadSources onAdd={onAdd} onImportPending={onImportPending} />
        </> : <LocalSource key={kind} kind={kind} onAdd={onAdd} />}
      </div>}
    </div>
  </div>;
}
