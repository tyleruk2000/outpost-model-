/**
 * A summary strip: the few facts a page is about, in one row at its top, each a label,
 * a value and a short line saying what the value is. It answers "what is this?" before
 * any chart does; every value is also on the page below, with its explanation. See
 * DESIGN.md "Summary strip".
 */

import type { ReactNode } from "react";
import "./SummaryStrip.css";

export interface SummaryItem {
  label: string;
  value: ReactNode;
  /** What the value is, or where it comes from, in a short line. */
  detail?: ReactNode;
}

export function SummaryStrip({ label, items }: { label: string; items: SummaryItem[] }) {
  return <section className="summary-strip" aria-label={label}>
    <dl className="summary-strip__list">
      {items.map((item) => <div key={item.label} className="summary-strip__item">
        <dt>{item.label}</dt>
        <dd className="summary-strip__value">{item.value}</dd>
        {item.detail != null ? <dd className="summary-strip__detail">{item.detail}</dd> : null}
      </div>)}
    </dl>
  </section>;
}
