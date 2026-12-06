/**
 * "You are here" on a long page: every panel of Explore in a compact row that stays in
 * view under the app's header, the one in view marked. Choosing one goes to it. On a
 * narrow screen the row folds into one button that says which panel of how many is in
 * view and opens the list. Beside it sits what else must stay in reach as the panels
 * scroll past (the chosen token, with its neighbours a step away).
 */

import { type ReactNode, useEffect, useRef, useState } from "react";
import type { Section } from "./state";

/** Each panel's heading, as the page shows it. */
export const PANEL_TITLES: Record<Section, string> = {
  tokens: "Tokens",
  embeddings: "Embeddings",
  attention: "Attention",
  layers: "Layers",
  neurons: "Neurons",
  odds: "Next-token odds",
  attribution: "Which parts made the answer",
  surprise: "Surprise",
  walkthrough: "Walkthrough",
  step: "Step through",
  compare: "Compare",
};

/** A shorter name for the row, where the heading is long; it is the start of the heading. */
const SHORT: Partial<Record<Section, string>> = { attribution: "Which parts" };

export interface PanelIndexProps {
  /** The panels on the page, in page order. */
  panels: Section[];
  /** The panel in view, if any. */
  current: Section | null;
  onGo: (section: Section) => void;
  children?: ReactNode;
}

export function PanelIndex({ panels, current, onGo, children }: PanelIndexProps) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  // The bar's height, for the panels' scroll margin, so a panel scrolled to starts below it.
  useEffect(() => {
    const bar = ref.current;
    const page = bar?.closest<HTMLElement>(".explore");
    if (!bar || !page || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => page.style.setProperty("--explore-index-height", `${bar.offsetHeight}px`));
    observer.observe(bar);
    return () => observer.disconnect();
  }, []);
  const here = current !== null ? panels.indexOf(current) : -1;
  const summary = here >= 0 && current ? `Panel ${here + 1} of ${panels.length}: ${PANEL_TITLES[current]}` : `Panels on this page: ${panels.length}`;

  return (
    <div className="panel-index" ref={ref}>
      <nav className={open ? "panel-index__nav panel-index__nav--open" : "panel-index__nav"} aria-label="Panels on this page">
        <button type="button" className="panel-index__toggle" aria-expanded={open} onClick={() => setOpen((was) => !was)}>
          {summary}
          <span className="panel-index__chevron" aria-hidden="true">
            {open ? "▴" : "▾"}
          </span>
        </button>
        <span className="panel-index__caption" aria-hidden="true">
          On this page
        </span>
        <ol className="panel-index__list">
          {panels.map((section, index) => {
            const title = PANEL_TITLES[section];
            const short = SHORT[section];
            const isHere = section === current;
            return (
              <li key={section} className={index < here ? "panel-index__item panel-index__item--passed" : "panel-index__item"}>
                <button
                  type="button"
                  className={isHere ? "panel-index__link panel-index__link--here" : "panel-index__link"}
                  data-no-explain="navigation"
                  aria-current={isHere ? "location" : undefined}
                  aria-label={short ? title : undefined}
                  onClick={() => {
                    setOpen(false);
                    onGo(section);
                  }}
                >
                  {short ?? title}
                </button>
              </li>
            );
          })}
        </ol>
      </nav>
      {children ? <div className="panel-index__aside">{children}</div> : null}
    </div>
  );
}
