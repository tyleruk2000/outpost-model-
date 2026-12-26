import { useId, useMemo, useState } from "react";
import { Explained } from "../../../components/ControlHelp";
import { formatCount, formatProbability } from "../../../components/format";
import { TableScroll } from "../../../components/TableScroll";
import { exactText, visibleText } from "../../../components/TokenStrip";
import { byteHex, pieceCaption } from "../../tokenisers/tokeniserOriginModel";
import type { FrequencyResult } from "./tokenFrequencyApi";

const PAGE_SIZE = 20;
const BAR_COUNT = 6;

type Entry = { id: number; count: number; label: string; unknown: boolean; partial: boolean; encoded?: string };

function bytesOf(base64: string) {
  return Uint8Array.from(atob(base64), byte => byte.charCodeAt(0));
}

function describeEntries(result: FrequencyResult): Entry[] {
  const vocabulary = result.vocabulary;
  const complete = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  const preview = new TextDecoder("utf-8", { ignoreBOM: true });
  return result.counts.map((count, id) => {
    const encoded = vocabulary.pieces[id]!;
    if (vocabulary.type !== "bpe") return { id, count, label: encoded, unknown: id === vocabulary.unknown_id, partial: false };
    const bytes = bytesOf(encoded);
    try {
      return { id, count, label: complete.decode(bytes), unknown: false, partial: false, encoded };
    } catch {
      return { id, count, label: preview.decode(bytes), unknown: false, partial: true, encoded };
    }
  });
}

function caption(entry: Entry) {
  return entry.unknown ? "Unknown token" : visibleText(pieceCaption(entry.label));
}

function occurrences(count: number) {
  return `${formatCount(count)} ${count === 1 ? "occurrence" : "occurrences"}`;
}

function Bars({ title, entries, largest, selected, select }: {
  title: string; entries: Entry[]; largest: number; selected?: number; select: (id: number) => void;
}) {
  const heading = useId();
  return <section className="token-frequency-chart" aria-labelledby={heading}>
    <h3 id={heading}>{title}</h3>
    <ul>
      {entries.map(entry => <li key={entry.id}>
        <button className="token-frequency-bar selectable-card" type="button" data-no-explain="selection" aria-pressed={selected === entry.id}
          aria-label={`ID ${entry.id}, ${caption(entry)}, ${occurrences(entry.count)}`}
          onClick={() => select(entry.id)}>
          <code>{caption(entry)}</code>
          <span className="token-frequency-bar__track" aria-hidden="true">
            <span style={{ inlineSize: `${100 * entry.count / largest}%` }} />
          </span>
          <strong>{formatCount(entry.count)}</strong>
        </button>
      </li>)}
    </ul>
  </section>;
}

function OccurrenceBands({ entries }: { entries: Entry[] }) {
  const bands = new Map<number, number>();
  for (const { count } of entries) {
    const first = count === 0 ? 0 : 2 ** Math.floor(Math.log2(count));
    bands.set(first, (bands.get(first) ?? 0) + 1);
  }
  const largest = Math.max(...bands.values());
  return <details className="token-frequency-details">
    <summary>Vocabulary entries by number of occurrences</summary>
    <p>Each bar counts vocabulary entries in one occurrence range. Zero means that an entry’s ID appears nowhere in the verified split.</p>
    <ul aria-label="Occurrence ranges" className="token-frequency-bands">
      {[...bands].sort(([a], [b]) => a - b).map(([first, count]) => {
        const label = first <= 1 ? occurrences(first) : `${formatCount(first)}–${formatCount(2 * first - 1)} occurrences`;
        return <li key={first}>
          <span>{label}</span>
          <span className="token-frequency-bar__track" aria-hidden="true">
            <span style={{ inlineSize: `${100 * count / largest}%` }} />
          </span>
          <strong>{formatCount(count)} {count === 1 ? "entry" : "entries"}</strong>
        </li>;
      })}
    </ul>
  </details>;
}

function SelectedPiece({ entry, total }: { entry: Entry; total: number }) {
  return <div className="token-frequency-piece" aria-live="polite">
    <h3>Selected vocabulary ID {formatCount(entry.id)}</h3>
    <p>{formatCount(entry.count)} out of {formatCount(total)} stored IDs</p>
    <p>{entry.unknown ? "The frozen tokeniser uses this ID for a token missing from its vocabulary."
      : <> {entry.partial ? "Text preview" : "Token"} <code>{exactText(entry.label)}</code></>}</p>
    {entry.encoded !== undefined && <p>UTF-8 bytes <code>{byteHex(bytesOf(entry.encoded))}</code></p>}
    {entry.partial && <p>This token cannot be decoded as complete UTF-8 on its own. A token can start or end inside a
      Unicode code point. Some base bytes never occur in valid UTF-8 text.</p>}
  </div>;
}

export function FrequencyReadout({ result }: { result: FrequencyResult }) {
  const entries = useMemo(() => describeEntries(result), [result]);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<number>();
  const total = result.observed_ids;
  const positive = useMemo(() => entries.filter(entry => entry.count > 0), [entries]);
  const most = useMemo(() => [...positive].sort((a, b) => b.count - a.count || a.id - b.id).slice(0, BAR_COUNT), [positive]);
  const least = useMemo(() => [...positive].sort((a, b) => a.count - b.count || a.id - b.id).slice(0, BAR_COUNT), [positive]);
  const matching = useMemo(() => {
    const id = /^\d+$/.test(search.trim()) ? Number(search.trim()) : undefined;
    // Capitals do not matter, as in the tensor search: "the" finds "The" and "the" (lab-06k).
    const wanted = search.toLowerCase();
    return search === "" ? entries : entries.filter(entry => entry.id === id || entry.label.toLowerCase().includes(wanted) ||
      caption(entry).toLowerCase().includes(wanted));
  }, [entries, search]);
  const pages = Math.max(1, Math.ceil(matching.length / PAGE_SIZE));
  const shown = matching.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const chosen = selected === undefined ? undefined : entries[selected];
  const split = result.split === "train" ? "Training" : "Validation";
  function selectBar(id: number) {
    setSelected(id);
    setSearch("");
    setPage(Math.floor(id / PAGE_SIZE));
  }

  return <section className="token-frequency-results" aria-label="Verified token occurrence results">
    <header>
      <h2>Verified token occurrences</h2>
      <p>{split} split · Saved step {formatCount(result.source.step)}</p>
      <p><strong>{formatCount(total)} stored token IDs</strong> · {formatCount(entries.length)} frozen vocabulary entries</p>
    </header>
    {total === 0 ? <p>The verified split contains no token IDs.</p> : <>
      <div className="token-frequency-charts">
        <Bars title="Most common tokens" entries={most} largest={most[0]!.count} selected={selected} select={selectBar} />
        <Bars title="Least common observed tokens" entries={least} largest={most[0]!.count} selected={selected} select={selectBar} />
      </div>
      <p className="token-frequency-note">Both charts share one scale: a full bar is the most common token, {occurrences(most[0]!.count)}.
        {" "}Short bars in the second chart are tokens that appear rarely in this split{result.split === "train" ? ", so few training targets ask for them" : ""}.</p>
    </>}
    <OccurrenceBands entries={entries} />
    {chosen && <SelectedPiece entry={chosen} total={total} />}
    <div className="token-frequency-controls">
      <Explained id="microscope.frequencies.find">
        {control => <label className="field">
          <span className="field__label">Find by text or ID</span>
          <input {...control} className="field__input" type="search" value={search} spellCheck={false} onChange={event => {
            setSearch(event.currentTarget.value);
            setPage(0);
          }} />
        </label>}
      </Explained>
      <p role="status">{formatCount(matching.length)} matching {matching.length === 1 ? "entry" : "entries"}</p>
    </div>
    {shown.length > 0 ? <TableScroll label="Frozen vocabulary count table">
      <table className="data-table">
        <caption className="visually-hidden">Frozen vocabulary counts</caption>
        <thead><tr><th scope="col">ID</th><th scope="col">Token</th><th scope="col">Occurrences</th><th scope="col">Share of stored IDs</th></tr></thead>
        <tbody>{shown.map(entry => <tr key={entry.id}>
          <td><button className="button button--small" type="button" data-no-explain="selection" aria-label={`Inspect vocabulary ID ${entry.id}`}
            aria-pressed={entry.id === selected} onClick={() => setSelected(entry.id)}>{entry.id}</button></td>
          <td><code>{caption(entry)}</code>{entry.partial && <small className="token-frequency-note">UTF-8 preview</small>}</td>
          <td>{formatCount(entry.count)}</td>
          <td aria-label={total === 0 ? "No relative frequency" : undefined}>
            {total === 0 ? "—" : formatProbability(entry.count / total)}
          </td>
        </tr>)}</tbody>
      </table>
    </TableScroll> : <p>No vocabulary entries match this search.</p>}
    {pages > 1 && <div className="token-frequency-actions" role="group" aria-label="Vocabulary pages">
      <button className="button button--small" type="button" data-no-explain="paging" disabled={page === 0}
        onClick={() => setPage(current => current - 1)}>Previous entries</button>
      <span>Page {page + 1} of {pages}</span>
      <button className="button button--small" type="button" data-no-explain="paging" disabled={page + 1 === pages}
        onClick={() => setPage(current => current + 1)}>Next entries</button>
    </div>}
    <details className="token-frequency-details">
      <summary>Exact saved source</summary>
      <p>This observation describes the verified input recorded with the selected save. A new count verifies that source even when it can reuse the integer counts.</p>
      <dl>
        <dt>Stored input dataset</dt><dd><code>{result.input.dataset_id}</code></dd>
        <dt>Dataset fingerprint</dt><dd><code>{result.input.dataset_fingerprint}</code></dd>
        <dt>Prepared split fingerprint</dt><dd><code>{result.input.text_sha256}</code></dd>
        <dt>Ordered ID fingerprint</dt><dd><code>{result.input.ids_sha256}</code></dd>
        <dt>Frozen tokeniser fingerprint</dt><dd><code>{result.vocabulary.sha256}</code></dd>
        <dt>Saved model revision</dt><dd><code>{result.source.revision}</code></dd>
      </dl>
    </details>
  </section>;
}
