import type { ReactNode } from "react";
import "./VisualReading.css";

/** Domain-specific reading of the caller's actual evidence; never starts work. */
export function VisualReading({ what, how, why, notice, source, limits }: {
  what: ReactNode; how: ReactNode; why: ReactNode; notice?: ReactNode;
  source: ReactNode; limits: ReactNode;
}) {
  return <section className="visual-reading" aria-label="Reading this visual">
    <dl className="visual-reading__overview">
      <div><dt>What you are seeing</dt><dd>{what}</dd></div>
      <div><dt>How to read it</dt><dd>{how}</dd></div>
      <div><dt>Why it matters</dt><dd>{why}</dd></div>
    </dl>
    {notice != null && <p className="visual-reading__notice"><strong>Notice here. </strong>{notice}</p>}
    <details>
      <summary>Where these numbers come from, and their limits</summary>
      <dl className="visual-reading__evidence">
        <div><dt>Source of this view</dt><dd>{source}</dd></div>
        <div><dt>What this cannot tell you</dt><dd>{limits}</dd></div>
      </dl>
    </details>
  </section>;
}
