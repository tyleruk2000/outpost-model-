/**
 * A ranked list drawn as horizontal bars: next-token candidates, nearest neighbours,
 * the size of the residual stream layer by layer.
 *
 * Each row has its label, a bar as long as its value (against the largest value, or
 * `max`), and the value in numbers. An optional second value is drawn as a thinner
 * bar under the first and written beside it, to compare two versions of the same
 * list (the model's own probability against the one after temperature and top-k).
 * The numbers are always written, so the bars are never the only way to read them.
 * A value of null is one not known (a token outside a list of the likeliest): it has
 * no bar, and the item's `missing` (or `compareMissing`) text is written in its place.
 *
 * With `onSelect`, each row is a button (in the Tab order, chosen with Enter, Space or
 * a click), so a screen can act on the row chosen. What choosing a row does depends on
 * the screen, so the caller says: `action`, the registry id of the explanation drawn
 * once above the list and read with every row, or `noExplain`, the reason a row that
 * only selects what is shown needs none (`content/controls/README.md`; the inventory
 * script checks every call site).
 */

import type { ReactNode } from "react";
import { ControlHelp, useExplained } from "./ControlHelp";
import { formatValue } from "./chart";
import "./BarList.css";

export interface BarItem {
  key: string | number;
  label: ReactNode;
  /** Null when not known: no bar, and the item's `missing` text instead of a number. */
  value: number | null;
  /** A second value to compare with `value`; null when not known. */
  compare?: number | null;
  /** Written for a `value` that is not known, such as "≤ 0.4%"; "?" by default. */
  missing?: ReactNode;
  compareMissing?: ReactNode;
}

/** What choosing a row does: a registry action, or the reason it needs none. */
export type RowChoice =
  | { onSelect?: undefined; action?: undefined; noExplain?: undefined }
  | { onSelect: ((index: number) => void) | undefined; action: string; noExplain?: undefined }
  | { onSelect: ((index: number) => void) | undefined; noExplain: "selection" | "view" | "navigation"; action?: undefined };

interface BarListOwnProps {
  items: BarItem[];
  /** What the list is, for screen readers. */
  label: string;
  /** The value a full-length bar stands for; by default the largest value in the list. */
  max?: number;
  format?: (value: number) => string;
  /** How the second value is written, when it is another kind of number from the first (a count's share beside a chance); `format` by default. */
  compareFormat?: (value: number) => string;
  /** What `value` is, named in a legend when there is a second value. */
  valueName?: string;
  compareName?: string;
  /** The index of a row to mark as chosen. */
  selected?: number;
  /** What to say when there are no items. */
  empty?: string;
}

export type BarListProps = BarListOwnProps & RowChoice;

function widthOf(value: number, max: number): string {
  if (!(max > 0)) return "0%";
  const share = Math.max(0, Math.min(1, value / max));
  return `${Math.round(share * 1000) / 10}%`;
}

export function BarList({ items, label, max, format = formatValue, compareFormat = format, valueName, compareName, onSelect, action, selected, empty = "Nothing to show." }: BarListProps) {
  const explained = useExplained(action ?? "", "action");
  if (items.length === 0) return <p className="bar-list__empty">{empty}</p>;
  const comparing = items.some((item) => item.compare !== undefined);
  const largest = max ?? Math.max(...items.map((item) => Math.max(item.value ?? Number.NEGATIVE_INFINITY, item.compare ?? Number.NEGATIVE_INFINITY)));
  const written = (value: number | null, missing: ReactNode = "?", as = format) => (value === null ? <span className="bar-list__missing">{missing}</span> : as(value));

  return (
    <div className="bar-list-frame">
      {onSelect && action ? <ControlHelp {...explained.help} /> : null}
      {comparing && (valueName || compareName) ? (
        <p className="bar-list__legend">
          <span className="bar-list__legend-item">
            <span className="bar-list__swatch bar-list__swatch--value" aria-hidden="true" />
            <span className="bar-list__key">{valueName}</span>
          </span>
          <span className="bar-list__legend-item">
            <span className="bar-list__swatch bar-list__swatch--compare" aria-hidden="true" />
            <span className="bar-list__key">{compareName}</span>
          </span>
        </p>
      ) : null}
      <ol className={comparing ? "bar-list bar-list--comparing" : "bar-list"} aria-label={label}>
        {items.map((item, index) => {
          const body = (
            <>
              <span className="bar-list__label">{item.label}</span>
              <span className="bar-list__track" aria-hidden="true">
                <span className="bar-list__bar bar-list__bar--value" style={{ inlineSize: item.value === null ? "0%" : widthOf(item.value, largest) }} />
                {item.compare !== undefined && item.compare !== null ? (
                  <span className="bar-list__bar bar-list__bar--compare" style={{ inlineSize: widthOf(item.compare, largest) }} />
                ) : null}
              </span>
              <span className="bar-list__value">
                {valueName && comparing ? <span className="visually-hidden">{valueName} </span> : null}
                {written(item.value, item.missing)}
              </span>
              {comparing ? (
                <span className="bar-list__value bar-list__value--compare">
                  {item.compare !== undefined ? (
                    <>
                      {compareName ? <span className="visually-hidden">{compareName} </span> : null}
                      {written(item.compare, item.compareMissing, compareFormat)}
                    </>
                  ) : null}
                </span>
              ) : null}
            </>
          );
          const className = selected === index ? "bar-list__row bar-list__row--selected" : "bar-list__row";
          return (
            <li key={item.key} className="bar-list__item">
              {onSelect ? (
                <button type="button" className={className} aria-pressed={selected === undefined ? undefined : selected === index}
                  data-action={action} aria-describedby={action ? explained.help.describedId : undefined} onClick={() => onSelect(index)}>
                  {body}
                </button>
              ) : (
                <div className={className}>{body}</div>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
