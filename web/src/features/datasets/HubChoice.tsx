import { useId, useState } from "react";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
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
  const columnHelp = useExplained("datasets.hub.column");
  const columnId = useId();
  const textHelp = useId();
  const allowSize = useId();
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
      <ControlHelp {...columnHelp.help} />
      <div className="hub-preview" tabIndex={0} role="region" aria-label="Columns in this split">
        <table className="data-table"><caption className="visually-hidden">Columns in this split</caption>
          <thead><tr><th scope="col" id={`${columnId}-use`}>Use</th><th scope="col">Column</th><th scope="col">Type</th></tr></thead>
          <tbody>{config.columns.map((c, index) => <tr key={c.name}>
            <td><input type="checkbox" aria-labelledby={`${columnId}-use ${columnId}-${index}`} data-explain="datasets.hub.column" checked={columns.includes(c.name)}
              aria-describedby={columnHelp.control["aria-describedby"]}
              disabled={!c.text || !validColumn(c.name) || (!columns.includes(c.name) && columns.length >= 20)}
              onChange={e => chooseColumn(c.name, e.target.checked)} /></td>
            <th scope="row" id={`${columnId}-${index}`}><code>{c.name}</code></th>
            <td>{c.type}{c.text && !validColumn(c.name) && " · the lab cannot use this column name"}</td>
          </tr>)}</tbody>
        </table>
      </div>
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
    <Explained id="datasets.hub.text_limit">
      {control => <>
        <label className="field"><span className="field__label">Text limit (bytes)</span>
          <input {...control} className="field__input field__input--mono" type="number" min={1} max={split.cap_bytes} step={1} value={textLimit}
            aria-describedby={`${control["aria-describedby"]} ${textHelp}`}
            onChange={e => { setTextLimit(e.target.value); setConfirmed(false); }} />
        </label>
        <p className="field__help" id={textHelp}>Take whole rows in file order until the text limit is reached. The cap for all sources in a dataset is {formatBytes(split.cap_bytes)}.</p>
      </>}
    </Explained>
    {!validText && <p className="note">Enter a whole number from 1 to {formatCount(split.cap_bytes)} bytes.</p>}
    <Explained id="datasets.hub.join">
      {control => <label className="field"><span className="field__label">Between rows</span>
        <select {...control} className="field__input" value={separator} onChange={e => setSeparator(e.target.value)}>
          <option value={"\n\n"}>Blank line</option><option value={"\n"}>New line</option>
          <option value=" ">Space</option><option value="custom">Custom separator</option>
        </select>
      </label>}
    </Explained>
    {separator === "custom" && <Explained id="datasets.hub.separator">
      {control => <label className="field"><span className="field__label">Row separator (up to 100 characters)</span>
        <textarea {...control} className="field__input" maxLength={100} rows={2} value={custom} onChange={e => setCustom(e.target.value)} />
      </label>}
    </Explained>}
    {needsConsent && <div className="hub-cost hub-stack">
      <h4>Download size</h4>
      <p>Up to <strong>{formatBytes(maxTransfer)}</strong> from Hugging Face and its storage hosts, taken a file at a time until the text limit is reached.
        {split.first_file_bytes != null && <> The first file needs {formatCount(split.first_file_bytes)} bytes.</>}</p>
      <Explained id="datasets.hub.download_limit" live={<p>Up to {formatBytes(maxTransfer)} in {formatCount(split.parquet_files)} Parquet {split.parquet_files === 1 ? "file" : "files"} for this split{split.first_file_bytes != null ? `; the first file is ${formatCount(split.first_file_bytes)} bytes` : ""}. {disk?.free_after_bytes == null ? "Free disk space is unknown." : `${formatBytes(disk.free_after_bytes)} free after planned writes.`}</p>}>
        {control => <label className="field"><span className="field__label">Download limit (bytes)</span>
          <input {...control} className="field__input field__input--mono" type="number" min={firstFile} max={maxTransfer} step={1} value={budget}
            onChange={e => { setBudget(e.target.value); setConfirmed(false); }} />
        </label>}
      </Explained>
      {!validBudget && <p className="note">Allow at least {formatCount(firstFile)} bytes for the first file and up to {formatCount(maxTransfer)} bytes for the split.</p>}
      {split.needs_download && <p className="field__help">You can follow large files on <Link to="/downloads">Downloads and tasks</Link>.</p>}
      <Explained id="datasets.hub.allow">
        {control => <>
          <label className="choice"><input {...control} type="checkbox" disabled={!validBudget || !validText || !!problem} checked={confirmed}
            aria-describedby={`${control["aria-describedby"]} ${allowSize}`}
            onChange={e => setConfirmed(e.target.checked)} />Allow this download</label>
          <p className="field__help" id={allowSize}>The lab may download up to {validBudget ? formatCount(downloadBytes) : "the chosen number of"} bytes.</p>
        </>}
      </Explained>
    </div>}
    <p className="field__help">{disk?.free_after_bytes == null ? "Free disk space is unknown." :
      `After planned writes, ${formatBytes(disk.free_after_bytes)} is free. The minimum disk reserve is ${formatBytes(disk.reserve_bytes)}.`}
      {" "}The lab checks space before each file.</p>
    <Explained action="datasets.hub.add">
      {control => <button {...control} type="button" className="button" disabled={!ready} onClick={add}>Add Hub source</button>}
    </Explained>
  </div>;
}
