/**
 * Signed values as bars either side of zero: how far each part of the model pushed a
 * score up or down.
 *
 * Each row has its label, a bar from the centre line (to the right for a value above
 * zero, to the left for one below, as long as its size against the largest size in
 * the list) and the value written with its sign, so neither the colour nor the
 * direction is the only way to read it. The colours are the diverging scale's two
 * ends (`--diverge-neg-3`, `--diverge-pos-3`), named in the legend with the axis's
 * ends and centre.
 *
 * Rows may be grouped (`group`, consecutive rows sharing one), each group a list of
 * its own under its name. With `onSelect`, a row marked `selectable` is a toggle
 * button (`pressed`), in the Tab order; `tag` is written after the label (such as
 * "off"), so a state is said in words, not only shown. What a toggle does depends on
 * the screen, so the caller passes `action` (or `noExplain`), as for `BarList`.
 */

import { type ReactNode, useId } from "react";
import type { RowChoice } from "./BarList";
import { ControlHelp, useExplained } from "./ControlHelp";
import { formatValue } from "./chart";
import "./SignedBars.css";

export interface SignedItem {
  key: string | number;
  label: ReactNode;
  value: number;
  /** The heading of the group the row is in. */
  group?: string;
  /** Whether the row can be chosen (with `onSelect`). */
  selectable?: boolean;
  /** For a selectable row: whether its toggle is on. */
  pressed?: boolean;
  /** Said after the label, such as "off". */
  tag?: ReactNode;
  /** What choosing the row does, for screen readers: "Switch off layer 1, head 2". */
  action?: string;
}

interface SignedBarsOwnProps {
  items: SignedItem[];
  /** What the bars are, for screen readers. */
  label: string;
  format?: (value: number) => string;
  /** What a value below zero and one above zero mean, for the legend. */
  negativeName: string;
  positiveName: string;
}

export type SignedBarsProps = SignedBarsOwnProps & RowChoice;

const MINUS = "−";

/** A value with its sign: "+1.2", "−0.35", "0". */
export function formatSigned(value: number, format: (value: number) => string = formatValue): string {
  if (value > 0) return `+${format(value)}`;
  if (value < 0) return `${MINUS}${format(-value)}`;
  return format(0);
}

function share(value: number, largest: number): string {
  if (!(largest > 0)) return "0%";
  return `${Math.round(Math.min(1, Math.abs(value) / largest) * 1000) / 10}%`;
}

export function SignedBars({ items, label, format = formatValue, negativeName, positiveName, onSelect, action }: SignedBarsProps) {
  const id = useId();
  const explained = useExplained(action ?? "", "action");
  if (items.length === 0) return <p className="signed-bars__empty">Nothing to show.</p>;
  const largest = Math.max(...items.map((item) => Math.abs(item.value)));

  // Consecutive rows with the same group make one list.
  const groups: { name: string | undefined; rows: { item: SignedItem; index: number }[] }[] = [];
  items.forEach((item, index) => {
    const last = groups[groups.length - 1];
    if (last && last.name === item.group) last.rows.push({ item, index });
    else groups.push({ name: item.group, rows: [{ item, index }] });
  });

  const row = (item: SignedItem, index: number) => {
    const body = (
      <>
        <span className="signed-bars__label">
          {item.label}
          {item.tag ? <span className="signed-bars__tag">{item.tag}</span> : null}
        </span>
        <span className="signed-bars__track" aria-hidden="true">
          <span className="signed-bars__half signed-bars__half--negative">
            {item.value < 0 ? <span className="signed-bars__bar signed-bars__bar--negative" style={{ inlineSize: share(item.value, largest) }} /> : null}
          </span>
          <span className="signed-bars__half signed-bars__half--positive">
            {item.value > 0 ? <span className="signed-bars__bar signed-bars__bar--positive" style={{ inlineSize: share(item.value, largest) }} /> : null}
          </span>
        </span>
        <span className="signed-bars__value">{formatSigned(item.value, format)}</span>
      </>
    );
    const className = item.pressed ? "signed-bars__row signed-bars__row--pressed" : "signed-bars__row";
    return (
      <li key={item.key} className="signed-bars__item">
        {onSelect && item.selectable ? (
          <button type="button" className={className} aria-pressed={item.pressed ?? false}
            data-action={action} aria-describedby={action ? explained.help.describedId : undefined} onClick={() => onSelect(index)}>
            {item.action ? <span className="visually-hidden">{item.action}: </span> : null}
            {body}
          </button>
        ) : (
          <div className={className}>{body}</div>
        )}
      </li>
    );
  };

  return (
    <div className="signed-bars" role="group" aria-label={label}>
      <div className="signed-bars__legend">
        <span className="signed-bars__key">
          <span className="signed-bars__swatch signed-bars__swatch--negative" aria-hidden="true" />
          {negativeName} (below 0, to the left)
        </span>
        <span className="signed-bars__key">
          <span className="signed-bars__swatch signed-bars__swatch--positive" aria-hidden="true" />
          {positiveName} (above 0, to the right)
        </span>
      </div>
      {onSelect && action && items.some((item) => item.selectable) ? <ControlHelp {...explained.help} /> : null}
      <div className="signed-bars__row signed-bars__axis" aria-hidden="true">
        <span />
        <span className="signed-bars__ticks">
          <span>{formatSigned(-largest, format)}</span>
          <span>0</span>
          <span>{formatSigned(largest, format)}</span>
        </span>
        <span />
      </div>
      {groups.map((group, at) => {
        const headingId = `${id}-${at}`;
        return (
          <div key={`${group.name ?? ""}-${at}`} className="signed-bars__group">
            {group.name ? (
              <p className="signed-bars__heading" id={headingId}>
                {group.name}
              </p>
            ) : null}
            <ol className="signed-bars__list" aria-labelledby={group.name ? headingId : undefined} aria-label={group.name ? undefined : label}>
              {group.rows.map(({ item, index }) => row(item, index))}
            </ol>
          </div>
        );
      })}
    </div>
  );
}
