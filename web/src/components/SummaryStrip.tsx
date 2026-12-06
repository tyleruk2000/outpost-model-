/**
 * A summary strip: the few facts a page is about, in one row at its top, each a label,
 * a value and a short line saying what the value is. It answers "what is this?" before
 * any chart does; every value is also on the page below, with its explanation. See
 * DESIGN.md "Summary strip".
 *
 * `compact` (a phone-narrow window): only the items marked `key` are drawn, values
 * only, side by side, so the page's first picture still fits in the first screen.
 * One disclosure button opens every item with its line, in place.
 */

import { type ReactNode, useId, useState } from "react";
import "./SummaryStrip.css";

export interface SummaryItem {
  label: string;
  value: ReactNode;
  /** What the value is, or where it comes from, in a short line. */
  detail?: ReactNode;
  /** Shown in the compact strip; the others wait behind its disclosure. */
  key?: boolean;
}

const COUNTS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

export function SummaryStrip({ label, items, compact = false }: { label: string; items: SummaryItem[]; compact?: boolean }) {
  const [open, setOpen] = useState(false);
  const listId = useId();
  const folded = compact && !open && items.some((item) => item.key);
  const shown = folded ? items.filter((item) => item.key) : items;
  return <section className={folded ? "summary-strip summary-strip--compact" : "summary-strip"} aria-label={label}>
    <dl className="summary-strip__list" id={listId}>
      {shown.map((item) => <div key={item.label} className="summary-strip__item">
        <dt>{item.label}</dt>
        <dd className="summary-strip__value">{item.value}</dd>
        {item.detail != null && !folded ? <dd className="summary-strip__detail">{item.detail}</dd> : null}
      </div>)}
    </dl>
    {compact && items.some((item) => item.key) ? <button type="button" className="summary-strip__more" aria-expanded={open}
      aria-controls={listId} onClick={() => setOpen((was) => !was)}>
      {open ? "Show only the key facts" : `All ${COUNTS[items.length] ?? items.length} facts and what they mean`}
    </button> : null}
  </section>;
}
