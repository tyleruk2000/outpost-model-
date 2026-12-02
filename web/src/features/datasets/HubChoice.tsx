import { useState } from "react";
import { Link } from "react-router";
import type { HubDatasetSource } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import { count, directFetchLimit, needsConfirmation, splitProblem, validColumn, type HubConfig, type HubSelection, type HubSplit } from "./hub";

export type AddHubSource = (source: HubDatasetSource, label: string) => void;

export function HubChoice({ selection, config, split, onAdd }: {
  selection: HubSelection; config: HubConfig; split: HubSplit; onAdd: AddHubSource;
}) {
  const { detail, disk } = selection;
  const [columns, setColumns] = useState<string[]>(() => config.columns.filter(c => c.text && validColumn(c.name)).slice(0, 1).map(c => c.name));
  const [textLimit, setTextLimit] = useState(String(Math.min(directFetchLimit, split.cap_bytes)));
  const [budget, setBudget] = useState(String(Math.min(split.download_bytes_at_most, split.cap_bytes)));
  const [confirmed, setConfirmed] = useState(false);
  const [separator, setSeparator] = useState("\n\n");
  const [custom, setCustom] = useState("");
  const join = separator === "custom" ? custom : separator;
  const textBytes = Number(textLimit);
  const downloadBytes = Number(budget);
  const needsConsent = needsConfirmation(split, textBytes);
  const firstFile = Math.max(1, split.first_file_bytes ?? split.download_bytes_at_most);
  const maxTransfer = split.download_bytes_at_most;
  const validText = Number.isSafeInteger(textBytes) && textBytes >= 1 && textBytes <= split.cap_bytes;
  const validBudget = Number.isSafeInteger(downloadBytes) && downloadBytes >= firstFile && downloadBytes <= maxTransfer;
  const problem = splitProblem(split, disk);
  const ready = !problem && columns.length > 0 && validText && (!needsConsent || (confirmed && validBudget));
  const preview = detail.preview;

  function add() {
    if (!ready) return;
    onAdd({ type: "hub", id: detail.id, config: config.name, split: split.name, columns, join, max_bytes: textBytes,
      ...(needsConsent ? { confirmed_bytes: downloadBytes } : {}) }, `${detail.id} · ${config.name}/${split.name} · ${columns.join(", ")}`);
  }
  function chooseColumn(name: string, checked: boolean) {
    setColumns(current => checked ? [...current, name] : current.filter(c => c !== name));
    setConfirmed(false);
  }

  return <div className="hub-stack">
    <p className="field__help">These counts describe the files the Hub lists for {config.name}/{split.name}. Parquet bytes measure the files to transfer. The uncompressed size describes their data before the lab chooses columns and extracts text.</p>
    <dl className="hub-facts">
      <div><dt>Rows in split</dt><dd>{count(split.rows)}</dd></div>
      <div><dt>Uncompressed size</dt><dd>{split.bytes === null ? "Unknown" : formatBytes(split.bytes)}</dd></div>
      <div><dt>Parquet files</dt><dd>{formatCount(split.parquet_files)} · {formatBytes(split.parquet_bytes)}</dd></div>
      <div><dt>Largest file</dt><dd>{split.largest_file_bytes === null ? "Unknown" : formatBytes(split.largest_file_bytes)}</dd></div>
    </dl>
    {detail.partial && <p className="note">The Hub has converted only part of this dataset. These sizes cover its listed files.</p>}
    {problem && <p className="note" role="status">{problem}</p>}
    <fieldset className="field">
      <legend className="field__label">Columns</legend>
      <p className="field__help">Choose up to 20 text columns. Their text is joined in the order you select them, one column per line.</p>
      {config.columns.map(c => <label className="choice" key={c.name}>
        <input type="checkbox" checked={columns.includes(c.name)}
          disabled={!c.text || !validColumn(c.name) || (!columns.includes(c.name) && columns.length >= 20)}
          onChange={e => chooseColumn(c.name, e.target.checked)} />
        <span><code>{c.name}</code> · {c.type}{c.text && !validColumn(c.name) && " · the lab cannot use this column name"}</span>
      </label>)}
      {!config.columns.some(c => c.text && validColumn(c.name)) && <p className="note">This configuration has no selectable text columns.</p>}
    </fieldset>
    <section className="hub-stack" aria-label="Preview">
      <h4>Preview</h4>
      <p className="field__help">This preview comes from the selected Hub split before the lab builds a dataset. A row is one source record. Each selected column supplies part of that record’s text, in the order shown. Up to 20 rows and 1,000 characters per text cell are shown. A dash means the preview has no text for that cell.</p>
      {preview?.reason && <p className="note">{preview.reason}</p>}
      {preview && preview.rows.length > 0 && columns.length > 0
        ? <div className="hub-preview" tabIndex={0} aria-label="Preview rows" role="region">
            <table className="data-table"><caption className="visually-hidden">First {preview.rows.length} rows, selected columns</caption>
              <thead><tr><th scope="col">Row</th>{columns.map(name => <th scope="col" key={name}>{name}</th>)}</tr></thead>
              <tbody>{preview.rows.map((row, i) => <tr key={i}><th scope="row">{i + 1}</th>
                {columns.map(name => <td key={name}>{row[name] || "—"}</td>)}</tr>)}</tbody>
            </table>
          </div>
        : !preview?.reason && <p className="note">{columns.length === 0 ? "Select a text column to preview it." : "The Hub returned no preview rows."}</p>}
    </section>
    <label className="field"><span className="field__label">Text limit (bytes)</span>
      <input className="field__input field__input--mono" type="number" min={1} max={split.cap_bytes} step={1} value={textLimit}
        onChange={e => { setTextLimit(e.target.value); setConfirmed(false); }} />
      <span className="field__help">Take whole rows in file order until the text limit is reached. The cap for all sources in a dataset is {formatBytes(split.cap_bytes)}.</span>
    </label>
    {!validText && <p className="note">Enter a whole number from 1 to {formatCount(split.cap_bytes)} bytes.</p>}
    <label className="field"><span className="field__label">Between rows</span>
      <select className="field__input" value={separator} onChange={e => setSeparator(e.target.value)}>
        <option value={"\n\n"}>Blank line</option><option value={"\n"}>New line</option>
        <option value=" ">Space</option><option value="custom">Custom separator</option>
      </select>
    </label>
    {separator === "custom" && <label className="field"><span className="field__label">Row separator (up to 100 characters)</span>
      <textarea className="field__input" maxLength={100} rows={2} value={custom} onChange={e => setCustom(e.target.value)} />
    </label>}
    {needsConsent && <div className="hub-cost hub-stack">
      <h4>Download size</h4>
      <p>Up to <strong>{formatBytes(maxTransfer)}</strong> from Hugging Face and its storage hosts, taken a file at a time until the text limit is reached.
        {split.first_file_bytes != null && <> The first file needs {formatCount(split.first_file_bytes)} bytes.</>}</p>
      <label className="field"><span className="field__label">Download limit (bytes)</span>
        <input className="field__input field__input--mono" type="number" min={firstFile} max={maxTransfer} step={1} value={budget}
          onChange={e => { setBudget(e.target.value); setConfirmed(false); }} />
      </label>
      {!validBudget && <p className="note">Allow at least {formatCount(firstFile)} bytes for the first file and up to {formatCount(maxTransfer)} bytes for the split.</p>}
      {split.needs_download && <p className="field__help">You can follow large files on <Link to="/downloads">Downloads and tasks</Link>.</p>}
      <label className="choice"><input type="checkbox" disabled={!validBudget || !validText || !!problem} checked={confirmed}
        onChange={e => setConfirmed(e.target.checked)} /> Allow the lab to download up to {validBudget ? formatCount(downloadBytes) : "the chosen number of"} bytes.</label>
    </div>}
    <p className="field__help">{disk?.free_after_bytes == null ? "Free disk space is unknown." :
      `After planned writes, ${formatBytes(disk.free_after_bytes)} is free. The minimum disk reserve is ${formatBytes(disk.reserve_bytes)}.`}
      {" "}The lab checks space before each file.</p>
    <button type="button" className="button" disabled={!ready} onClick={add}>Add Hub source</button>
  </div>;
}
