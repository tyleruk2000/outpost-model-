import { useEffect, useId, useRef, useState } from "react";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { api } from "../../api/client";
import { HubChoice, type AddHubSource } from "./HubChoice";
import { count, hubPath, readHubSelection, type HubSelection, type HubSearch } from "./hub";
import "./HubSource.css";

export { validateHubSource } from "./hub";

interface Target { id: string; config?: string; split?: string }

function focusBackButton(button: HTMLButtonElement | null) {
  button?.focus();
}

export function HubSource({ onAdd }: { onAdd: AddHubSource }) {
  const [query, setQuery] = useState("");
  const searchHelp = useId();
  const openHelp = useExplained("datasets.hub.open", "action");
  const openName = useId();
  const [found, setFound] = useState<HubSearch | null>(null);
  const [target, setTarget] = useState<Target | null>(null);
  const [selection, setSelection] = useState<HubSelection | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const current = useRef<AbortController | null>(null);
  const returnToResult = useRef<string | null>(null);
  const detail = selection?.detail;
  const config = detail?.configs.find(c => c.name === target?.config);
  const split = config?.splits.find(s => s.name === target?.split);

  useEffect(() => () => current.current?.abort(), []);

  function clearDetail() {
    current.current?.abort();
    setBusy(false);
    setError(null);
    setSelection(null);
    setTarget(null);
  }
  function start() {
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    setBusy(true);
    setError(null);
    return controller.signal;
  }
  async function search() {
    if (!query.trim()) return;
    returnToResult.current = null;
    const signal = start();
    setFound(null);
    setTarget(null);
    setSelection(null);
    const params = new URLSearchParams({ search: query.trim(), limit: "20" });
    try {
      const result = await api.get<HubSearch>(hubPath + "?" + params, { signal });
      if (!signal.aborted) setFound(result);
    } catch (cause) {
      if (!signal.aborted) setError(cause);
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }
  async function open(next: Target) {
    const signal = start();
    if (target?.id !== next.id) setSelection(null);
    setTarget(next);
    try {
      const read = await readHubSelection(next.id, next.config, next.split, { signal });
      if (signal.aborted) return;
      setSelection(read);
      setTarget({ id: read.detail.id, config: read.detail.preview?.config, split: read.detail.preview?.split });
    } catch (cause) {
      if (!signal.aborted) setError(cause);
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }

  return <section className="hub-stack" aria-label="From Hugging Face">
    <Explained id="datasets.hub.query">
      {control => <>
        <label className="field">
          <span className="field__label">Search Hugging Face datasets</span>
          <input {...control} className="field__input" type="search" maxLength={200} value={query}
            aria-describedby={`${control["aria-describedby"]} ${searchHelp}`}
            onChange={e => { returnToResult.current = null; clearDetail(); setFound(null); setQuery(e.target.value); }}
            onKeyDown={e => { if (e.key === "Enter") { e.preventDefault(); void search(); } }} />
        </label>
        <p className="field__help" id={searchHelp}>Search sends your words to Hugging Face. Opening a result asks the Hub and its dataset viewer for the card, sizes and first 20 rows.</p>
      </>}
    </Explained>
    <Explained action="datasets.hub.search">
      {control => <button {...control} type="button" className="button" disabled={!query.trim() || (busy && !target)} onClick={() => void search()}>Search the Hub</button>}
    </Explained>
    {!target && found && <>
      {found.filtered > 0 && <p className="note">{count(found.filtered)} {found.filtered === 1 ? "result" : "results"} left out by the public text filter.</p>}
      {found.results.length === 0 ? <Empty title="No matching datasets" hint="Try another dataset name or topic." /> :
        <><ControlHelp {...openHelp.help} /><span id={`${openName}-label`} hidden>Open a Hub dataset</span><ul className="hub-results" aria-label="Search results">{found.results.map((result, index) => <li key={result.id} className="hub-stack">
          <button className="button hub-id" type="button" data-action="datasets.hub.open"
            aria-labelledby={`${openName}-label ${openName}-${index}`}
            aria-describedby={openHelp.control["aria-describedby"]} ref={el => {
            if (el && returnToResult.current === result.id) {
              el.focus();
              returnToResult.current = null;
            }
          }} onClick={() => {
            returnToResult.current = result.id;
            void open({ id: result.id });
          }}><span id={`${openName}-${index}`}>{result.id}</span></button>
          {result.description && <p>{result.description}</p>}
          <p className="field__help">Licence {result.licence || "not stated"} · {count(result.downloads)} downloads · {count(result.likes)} likes
            {result.rows && <> · {result.rows} rows</>}</p>
          {result.gated && <>
            <p className="note">{result.gated_reason || "This dataset requires access."}</p>
            <a href={result.url} target="_blank" rel="noreferrer">Dataset page on Hugging Face</a>
          </>}
        </li>)}</ul></>}
    </>}
    {target && <Explained action="datasets.hub.back">
      {control => <button {...control} className="button button--small" type="button" ref={focusBackButton} onClick={clearDetail}>Back to results</button>}
    </Explained>}
    {target && detail && <>
      <header className="hub-stack">
        <h3 className="hub-id">{detail.id}</h3>
        {detail.renamed_from && <p className="note">Previously named {detail.renamed_from}.</p>}
        {detail.card.map((p, i) => <p key={i}>{p}</p>)}
        <p>{detail.licence ? `Licence · ${detail.licence}` : detail.licence_note || "The dataset card states no licence."}</p>
        {detail.revision && <p className="field__help">Revision <code>{detail.revision}</code></p>}
        <a href={detail.url} target="_blank" rel="noreferrer">Dataset page on Hugging Face</a>
      </header>
      {detail.reason && <p className="note">{detail.reason}</p>}
      {detail.usable && !detail.gated && <div className="hub-picks">
        <Explained id="datasets.hub.config">
          {control => <label className="field"><span className="field__label">Configuration</span>
            <select {...control} className="field__input" value={target.config ?? ""} onChange={e => {
              const next = detail.configs.find(c => c.name === e.target.value);
              if (next) void open({ id: detail.id, config: next.name, split: next.splits[0]?.name });
            }}>{detail.configs.map(c => <option key={c.name}>{c.name}</option>)}</select>
          </label>}
        </Explained>
        {config && <Explained id="datasets.hub.split">
          {control => <label className="field"><span className="field__label">Split</span>
            <select {...control} className="field__input" value={target.split ?? ""} onChange={e => void open({ id: detail.id, config: config.name, split: e.target.value })}>
              {config.splits.map(s => <option key={s.name}>{s.name}</option>)}
            </select>
          </label>}
        </Explained>}
      </div>}
      {/* server/modellab/datasets/records.py RowSplit and split_rule(hub_rows=True): each row taken is a document;
          the cut moves to the row boundary nearest the start of the rows' last tenth of characters (lab-52o item 2). */}
      {config && <p className="section__note">Each row you take becomes a document of its own, with a blank line before the next. Whichever split you choose, the lab holds back whole rows for validation when the dataset is made: the last rows, from the row boundary nearest the start of the last tenth of their text. No row is cut between training and validation. A Hub split named validation or test is not used as the lab’s validation text.</p>}
    </>}
    {busy && <Loading label={target ? "Reading dataset details" : "Searching Hugging Face"} />}
    {error != null && <ErrorState error={error} retry={() => void (target ? open(target) : search())} />}
    {!busy && !error && detail?.usable && !detail.gated && selection && config && split &&
      <HubChoice selection={selection} config={config} split={split} onAdd={onAdd} />}
    <ExplainPanel topic="hub_datasets" />
  </section>;
}
