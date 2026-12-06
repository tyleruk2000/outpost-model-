import { useState } from "react";
import { BarList } from "../../components/BarList";
import { formatValue } from "../../components/chart";
import { tokenText } from "./TinyVisualsNetwork";
import type { Trace } from "./types";
import { partNumber } from "../../components/partNumbers";

const probability = new Intl.NumberFormat("en-GB", { style: "percent", maximumSignificantDigits: 3 }).format;
const pageSize = 16;

export function PredictionVisuals({ trace, position }: { trace: Trace; position: number }) {
  const [choice, setChoice] = useState<number | null>(null);
  const [page, setPage] = useState(0);
  const [tableOpen, setTableOpen] = useState(false);
  const vocabulary = trace.vocabulary!;
  const target = trace.targets![position]!;
  const before = trace.forward!.probabilities!.values;
  const after = trace.after_probabilities!.values;
  const start = position * vocabulary.length;
  const candidates = vocabulary.map((_, id) => ({ id, before: before[start + id]!, after: after[start + id]! }));
  const order = [...candidates].sort((a, b) => Math.max(b.before, b.after) - Math.max(a.before, a.after));
  const shortlist = order.slice(0, 5);
  if (!shortlist.some(candidate => candidate.id === target)) shortlist.push(candidates[target]!);
  if (choice !== null && !shortlist.some(candidate => candidate.id === choice)) shortlist.push(candidates[choice]!);
  const selected = candidates[choice ?? target]!;
  const last = Math.min(page + pageSize, candidates.length);
  const largest = Math.max(...before, ...after);

  return <>
    <div className="tiny-card-heading"><h4>Next-token prediction</h4><span>Position {partNumber(position)}</span></div>
    <p className="tiny-note">The largest chances in either pass, with the true next token. A full bar is {probability(largest)} at every position.</p>
    <BarList label={`Prediction candidates at position ${partNumber(position)}`} format={probability} max={largest}
      valueName="Before update" compareName="After update" selected={shortlist.findIndex(candidate => candidate.id === selected.id)}
      items={shortlist.map(({ id, before: previous, after: next }) => ({
        key: id, label: <>{tokenText(vocabulary, id)}{id === target && <small>True next token</small>}</>,
        value: previous, compare: next,
      }))}
      noExplain="selection" onSelect={index => setChoice(shortlist[index]!.id)} />
    <section className="tiny-cell-facts" aria-label="Selected prediction" aria-live="polite">
      <h5>{tokenText(vocabulary, selected.id)} · Token {selected.id}{selected.id === target ? " · True next token" : ""}</h5>
      <dl><div><dt>Before</dt><dd>{selected.before}</dd></div><div><dt>After</dt><dd>{selected.after}</dd></div></dl>
    </section>
    {trace.loss !== undefined && trace.after_loss !== undefined && <p className="tiny-note">
      Mean loss on this window {formatValue(trace.loss)} → {formatValue(trace.after_loss)} nats
      {trace.position_loss?.[position] !== undefined && <> · Position {partNumber(position)} before update {formatValue(trace.position_loss[position])} nats</>}
    </p>}
    <details className="tiny-detail" onToggle={event => setTableOpen(event.currentTarget.open)}>
      <summary>Exact predictions · {vocabulary.length} tokens</summary>
      {tableOpen && <>
        <div className="tiny-scroll" role="region" aria-label="Exact prediction table" tabIndex={0}><table><caption>Prediction at position {partNumber(position)} on the same input</caption>
          <thead><tr><th scope="col">Token</th><th scope="col">Before</th><th scope="col">After</th></tr></thead>
          <tbody>{candidates.slice(page, last).map(candidate => <tr key={candidate.id}
            className={selected.id === candidate.id ? "tiny-table__selected" : undefined}>
            <th scope="row"><button className="button" type="button" data-no-explain="selection" aria-pressed={selected.id === candidate.id}
              onClick={() => setChoice(candidate.id)}>{tokenText(vocabulary, candidate.id)} · {candidate.id}</button></th>
            <td>{candidate.before}</td><td>{candidate.after}</td>
          </tr>)}</tbody>
        </table></div>
        {candidates.length > pageSize && <div className="tiny-actions">
          <button type="button" className="button" data-no-explain="paging" disabled={page === 0} onClick={() => setPage(page - pageSize)}>Previous tokens</button>
          <button type="button" className="button" data-no-explain="paging" disabled={last === candidates.length} onClick={() => setPage(last)}>Next tokens</button>
        </div>}
      </>}
    </details>
    <p className="tiny-note">Both passes use the same recorded training input.</p>
  </>;
}
