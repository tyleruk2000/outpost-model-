/**
 * Intervals as rows: for each row a dot at its value, a thick bar for its 95% interval
 * and, when given, a thin outlined bar for a second method's interval, on one axis from
 * 0 to 1 (`domain: "rate"`) or from −1 to 1 with a line at 0 (`domain: "difference"`).
 * The evaluation lesson's design, "The shared pass-rate component".
 *
 * It draws the numbers it is given and computes no statistics: a row whose `low` and
 * `high` are null is the rule's verdict that no interval may be shown, drawn as the dot
 * alone with "no interval" in words and its `note` (the reason). `rateRow` builds a row
 * from counts with the rule applied.
 *
 * Every value is written as well as drawn: in the row, in the keyboard read-out (the plot
 * is one tab stop; the arrow keys, Home and End move from row to row) and in the table
 * twin under it, which carries every value. The marks differ in shape and fill as well
 * as colour, and the key names each in words. Rows stack their label above the axis on a
 * narrow frame or at a large text size, and sit on one line where there is room.
 */

import { type KeyboardEvent, useId, useState } from "react";
import { TableScroll } from "./TableScroll";
import { type Paired, rate, type Unit } from "./passRateStats";
import {
  formatDifference, formatRate, pairedCounts, type PairedNames, pairedWords, reasonSentence, type SentInterval,
} from "./passRateWords";
import "./Chart.css";
import "./IntervalChart.css";

export interface IntervalRow {
  id: string;
  label: string;
  value: number;
  /** null: the dot alone and "no interval", in words. */
  low: number | null;
  high: number | null;
  /** A second method's interval, drawn as a thin outlined bar. */
  second?: { low: number; high: number; label: string };
  /** The counts behind the value, shown in the row and the table. */
  right?: number;
  total?: number;
  /** Said under the row and in the table: the reason for no interval, or a verdict's sentence. */
  note?: string;
}

export interface IntervalChartProps {
  rows: IntervalRow[];
  /** 0 to 1, or −1 to 1 with a marked zero. */
  domain: "rate" | "difference";
  caption: string;
  /** What a row's value is: "Pass rate", "Difference in pass rate". */
  valueLabel: string;
  /** Where the numbers come from. */
  source: string;
}

const TICKS = {
  rate: [{ at: 0, text: "0" }, { at: 0.5, text: "0.5" }, { at: 1, text: "1" }],
  difference: [{ at: -1, text: "−1" }, { at: 0, text: "0" }, { at: 1, text: "+1" }],
};

/** Where `value` falls along the axis, as a share from 0 to 1 (clamped). */
function along(value: number, domain: IntervalChartProps["domain"]): number {
  const share = domain === "rate" ? value : (value + 1) / 2;
  return Math.min(1, Math.max(0, share));
}

const percent = (share: number) => `${Math.round(share * 1000) / 10}%`;

function Bar({ low, high, domain, second }: { low: number; high: number; domain: IntervalChartProps["domain"]; second?: boolean }) {
  const from = along(low, domain);
  const width = Math.max(0, along(high, domain) - from);
  const className = ["interval-chart__bar", second ? "interval-chart__bar--second" : "", width === 0 ? "interval-chart__bar--equal" : ""].filter(Boolean).join(" ");
  return <span className={className} style={{ insetInlineStart: percent(from), inlineSize: percent(width) }} />;
}

/** A label from the caller, to follow other words: its first letter in lower case. */
const following = (text: string) => text.charAt(0).toLowerCase() + text.slice(1);

export function IntervalChart({ rows, domain, caption, valueLabel, source }: IntervalChartProps) {
  const id = useId();
  const [current, setCurrent] = useState<number | null>(null);
  const format = domain === "rate" ? formatRate : formatDifference;
  const range = (low: number, high: number) => `${format(low)} to ${format(high)}`;
  const counts = (row: IntervalRow) => (row.right !== undefined && row.total !== undefined ? `${row.right} of ${row.total}` : null);
  const shown = (row: IntervalRow) => row.low !== null && row.high !== null;

  if (rows.length === 0) {
    return <figure className="interval-chart">
      <figcaption className="interval-chart__caption">{caption}</figcaption>
      <p className="interval-chart__empty">Nothing to draw yet.</p>
    </figure>;
  }

  const readout = (row: IntervalRow) => {
    const parts = [`${row.label}: ${following(valueLabel)} ${format(row.value)}`];
    parts.push(shown(row) ? `95% interval ${range(row.low!, row.high!)}` : "no interval");
    if (row.second) parts.push(`${row.second.label} ${range(row.second.low, row.second.high)}`);
    const count = counts(row);
    if (count) parts.push(count);
    return `${parts.join("; ")}.${row.note ? ` ${row.note}` : ""}`;
  };

  const onKeyDown = (event: KeyboardEvent) => {
    const at = current ?? 0;
    const moves: Record<string, number> = { ArrowUp: at - 1, ArrowLeft: at - 1, ArrowDown: at + 1, ArrowRight: at + 1, Home: 0, End: rows.length - 1 };
    const next = moves[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setCurrent(Math.max(0, Math.min(rows.length - 1, next)));
  };

  const seconds = [...new Set(rows.flatMap(row => (row.second ? [row.second.label] : [])))];
  const withCounts = rows.some(row => counts(row) !== null);
  const withNotes = rows.some(row => row.note);
  const ticks = TICKS[domain];
  const zero = domain === "difference" ? <span className="interval-chart__zero" style={{ insetInlineStart: "50%" }} /> : null;
  const tableName = `${caption}, as a table`;
  const shownRow = current === null ? undefined : rows[current];

  return <figure className="interval-chart">
    <figcaption className="interval-chart__caption" id={`${id}-caption`}>{caption}</figcaption>
    <div className="interval-chart__plot" role="group" aria-label={`${caption}: use the arrow keys to read each row`} tabIndex={0}
      aria-describedby={`${id}-readout`} onKeyDown={onKeyDown} onFocus={() => setCurrent(at => at ?? 0)} onBlur={() => setCurrent(null)}>
      <div className="interval-chart__row interval-chart__axis" aria-hidden="true">
        <span />
        <span className="interval-chart__ticks">
          {ticks.map(tick => <span key={tick.text} className="interval-chart__tick" style={{ insetInlineStart: percent(along(tick.at, domain)) }}>{tick.text}</span>)}
        </span>
        <span />
      </div>
      <ol className="interval-chart__rows" aria-label={caption}>
        {rows.map((row, index) => {
          const count = counts(row);
          return <li key={row.id} className="interval-chart__row" data-current={index === current ? "true" : undefined}>
            <span className="interval-chart__label">{row.label}</span>
            <span className="interval-chart__track" aria-hidden="true">
              {ticks.map(tick => <span key={tick.text} className="interval-chart__grid" style={{ insetInlineStart: percent(along(tick.at, domain)) }} />)}
              {zero}
              {shown(row) ? <Bar low={row.low!} high={row.high!} domain={domain} /> : null}
              {row.second ? <Bar low={row.second.low} high={row.second.high} domain={domain} second /> : null}
              <span className="interval-chart__point" style={{ insetInlineStart: percent(along(row.value, domain)) }} />
            </span>
            <span className="interval-chart__value">
              <span>{shown(row) ? `${format(row.value)} (${range(row.low!, row.high!)})` : `${format(row.value)}, no interval`}</span>
              {row.second ? <span className="interval-chart__aside">{row.second.label} {range(row.second.low, row.second.high)}</span> : null}
              {count ? <span className="interval-chart__aside">{count}</span> : null}
            </span>
            {row.note ? <span className="interval-chart__note">{row.note}</span> : null}
          </li>;
        })}
      </ol>
    </div>
    <p className="chart__readout" id={`${id}-readout`} data-testid="interval-readout" aria-live="polite">{shownRow ? readout(shownRow) : ""}</p>
    <ul className="interval-chart__key" aria-label="Key">
      <li><span className="interval-chart__swatch interval-chart__swatch--point" aria-hidden="true" />Dot: {following(valueLabel)}</li>
      <li><span className="interval-chart__swatch interval-chart__swatch--bar" aria-hidden="true" />Thick bar: 95% interval</li>
      {seconds.map(label => <li key={label}><span className="interval-chart__swatch interval-chart__swatch--second" aria-hidden="true" />Thin outlined bar: {label}</li>)}
      {domain === "difference" ? <li><span className="interval-chart__swatch interval-chart__swatch--zero" aria-hidden="true" />Line at 0: no difference</li> : null}
    </ul>
    <p className="interval-chart__source">Source: {source}</p>
    <TableScroll label={tableName}>
      <table className="data-table teaching-table">
        <caption>{tableName}</caption>
        <thead><tr>
          <th scope="col">Row</th>
          <th scope="col">{valueLabel}</th>
          <th scope="col">95% interval</th>
          {seconds.length ? <th scope="col">Second interval</th> : null}
          {withCounts ? <th scope="col">Counts</th> : null}
          {withNotes ? <th scope="col">Note</th> : null}
        </tr></thead>
        <tbody>{rows.map(row => <tr key={row.id}>
          <th scope="row" className="interval-chart__cell-label">{row.label}</th>
          <td className="data-table__num">{format(row.value)}</td>
          <td className="data-table__num">{shown(row) ? range(row.low!, row.high!) : "No interval"}</td>
          {seconds.length ? <td className="data-table__num">{row.second ? `${row.second.label}: ${range(row.second.low, row.second.high)}` : ""}</td> : null}
          {withCounts ? <td className="data-table__num">{counts(row) ?? ""}</td> : null}
          {withNotes ? <td className="interval-chart__cell-note">{row.note ?? ""}</td> : null}
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </figure>;
}

/** What `rateRow` needs: a row's name and its counts, with the server's interval if it sent one. */
export interface RateRowInput {
  id: string;
  label: string;
  right: number;
  total: number;
  unit: Unit;
  /** What one unit is, in the singular, for the reason: "case". */
  of: string;
  interval?: SentInterval;
}

/**
 * A row from counts, with the shared rule applied: the interval from `MIN_N` units (the
 * server's when sent, else `wilson`'s), none for the same request repeated, the reason
 * as the note. Null when nothing was scored, so no row is drawn for it. RangeError if
 * the counts cannot be a pass rate.
 */
export function rateRow({ id, label, right, total, unit, of, interval }: RateRowInput): IntervalRow | null {
  const found = rate(right, total, unit);
  if (found.rate === null) return null;
  const row: IntervalRow = { id, label, value: found.rate, low: null, high: null, right, total };
  if (!found.shown) return { ...row, note: reasonSentence(found.reason!, of) };
  return { ...row, low: interval ? interval.low : found.low, high: interval ? interval.high : found.high };
}

/** What `pairedRow` needs: a row's name, the server's paired comparison, and the words' names. */
export interface PairedRowInput {
  id: string;
  label: string;
  paired: Paired;
  names: PairedNames;
}

/**
 * A row for a `domain: "difference"` chart from the server's `paired`: the difference
 * as the dot, Bonett and Price's interval as the bar when the rule allows one, and the
 * disagreements and the verdict's fixed sentence as the note. Null when nothing was
 * scored, so no row is drawn for it.
 */
export function pairedRow({ id, label, paired, names }: PairedRowInput): IntervalRow | null {
  if (paired.difference === null) return null;
  const shownInterval = paired.shown && paired.low !== null && paired.high !== null;
  return {
    id, label, value: paired.difference,
    low: shownInterval ? paired.low : null,
    high: shownInterval ? paired.high : null,
    note: `${pairedCounts(paired, names)} ${pairedWords(paired.verdict, names)}`,
  };
}
