/**
 * The panel index, Explore's own navigation: every panel the model offers, grouped by
 * the question it answers ("What will it say next?", "Where is it looking?" ...), each
 * a link to its address with one line on what it shows. Explore shows one panel at a
 * time; choosing one here shows it and moves focus to it. In the index the arrow keys
 * (and Home and End) show the neighbouring panel at once, keeping focus in the index,
 * so a neighbour is one key press away. On a narrow screen the index folds into one
 * button that says which panel of how many is shown and opens the list. Beside it sits
 * what else must stay in reach (the chosen token, with its neighbours a step away).
 */

import { type KeyboardEvent, type MouseEvent, type ReactNode, useId, useRef, useState } from "react";
import { Link } from "react-router";
import { PANEL_QUESTIONS, panelOrder, type Section } from "./state";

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

/** What each panel shows, in one line for the index. */
export const PANEL_LINES: Record<Section, string> = {
  odds: "The chance of each possible next token.",
  step: "Write one token at a time, and branch.",
  tokens: "The prompt cut into the model's tokens.",
  embeddings: "The list of numbers each token becomes.",
  attention: "Which tokens, up to this one, each head reads.",
  layers: "The model's best guess after each block.",
  attribution: "Each part's share of the answer; switch parts off.",
  neurons: "What one feed-forward neuron responds to.",
  walkthrough: "Every calculation for one token, in order.",
  surprise: "How unexpected each token of a text was.",
  compare: "The same prompt on a second checkpoint, of this run or another.",
};

export interface PanelIndexProps {
  /** The panels this model offers. */
  panels: Section[];
  /** The panel shown. */
  current: Section;
  /** The address of a panel, for its link. */
  hrefFor: (section: Section) => string;
  /** Show a panel: "choose" moves focus to it; "step" (an arrow key) keeps focus in the index. */
  onGo: (section: Section, how: "choose" | "step") => void;
  children?: ReactNode;
}

const STEP_KEYS: Record<string, (here: number, last: number) => number> = {
  ArrowDown: (here, last) => Math.min(last, here + 1),
  ArrowRight: (here, last) => Math.min(last, here + 1),
  ArrowUp: (here) => Math.max(0, here - 1),
  ArrowLeft: (here) => Math.max(0, here - 1),
  Home: () => 0,
  End: (_here, last) => last,
};

export function PanelIndex({ panels, current, hrefFor, onGo, children }: PanelIndexProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const nav = useRef<HTMLElement>(null);
  const order = panelOrder(panels);
  const here = order.indexOf(current);
  const summary = here >= 0 ? `Panel ${here + 1} of ${order.length}: ${PANEL_TITLES[current]}` : `Panels on this page: ${order.length}`;

  const choose = (event: MouseEvent<HTMLAnchorElement>, section: Section) => {
    // A click with a modifier is the browser's: a new tab or window at that panel's address.
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    setOpen(false);
    onGo(section, "choose");
  };
  const step = (event: KeyboardEvent<HTMLElement>) => {
    const move = STEP_KEYS[event.key];
    const from = (event.target as HTMLElement).getAttribute("data-panel") as Section | null;
    if (!move || from === null) return;
    event.preventDefault();
    const next = order[move(order.indexOf(from), order.length - 1)];
    if (next === undefined || next === from) return;
    onGo(next, "step");
    nav.current?.querySelector<HTMLElement>(`[data-panel="${next}"]`)?.focus();
  };

  return (
    <div className="panel-index">
      <nav ref={nav} className={open ? "panel-index__nav panel-index__nav--open" : "panel-index__nav"} aria-label="Panels on this page" onKeyDown={step}>
        <button type="button" className="panel-index__toggle" aria-expanded={open} onClick={() => setOpen((was) => !was)}>
          {summary}
          <span className="panel-index__chevron" aria-hidden="true">
            {open ? "▴" : "▾"}
          </span>
        </button>
        <div className="panel-index__groups">
          <p className="panel-index__caption">Choose a question, then a panel. The arrow keys move to the next panel.</p>
          {PANEL_QUESTIONS.map((group, groupIndex) => {
            const shown = group.panels.filter((section) => panels.includes(section));
            if (shown.length === 0) return null;
            const questionId = `${id}-q${groupIndex}`;
            return (
              <div key={group.question} className="panel-index__group">
                <p className="panel-index__question" id={questionId}>{group.question}</p>
                <ol className="panel-index__list" aria-labelledby={questionId}>
                  {shown.map((section) => {
                    const isHere = section === current;
                    const lineId = `${id}-${section}`;
                    return (
                      <li key={section} className="panel-index__item">
                        <Link
                          to={hrefFor(section)}
                          replace
                          className={isHere ? "panel-index__link panel-index__link--here selectable" : "panel-index__link selectable"}
                          data-panel={section}
                          aria-current={isHere ? "page" : undefined}
                          aria-label={PANEL_TITLES[section]}
                          aria-describedby={lineId}
                          onClick={(event) => choose(event, section)}
                        >
                          <span className="panel-index__title">{PANEL_TITLES[section]}</span>
                          <span className="panel-index__line" id={lineId}>{PANEL_LINES[section]}</span>
                        </Link>
                      </li>
                    );
                  })}
                </ol>
              </div>
            );
          })}
        </div>
      </nav>
      {children ? <div className="panel-index__aside">{children}</div> : null}
    </div>
  );
}

/** Links to the panels either side of the one shown, in the index's order, under it. */
export function PanelNeighbours({ panels, current, hrefFor, onGo }: Omit<PanelIndexProps, "children">) {
  const order = panelOrder(panels);
  const here = order.indexOf(current);
  const before = here > 0 ? order[here - 1] : undefined;
  const after = here >= 0 ? order[here + 1] : undefined;
  if (!before && !after) return null;
  const go = (event: MouseEvent<HTMLAnchorElement>, section: Section) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    onGo(section, "choose");
  };
  return (
    <nav className="panel-neighbours" aria-label="Neighbouring panels">
      {before ? <Link to={hrefFor(before)} replace className="panel-neighbours__link" onClick={(event) => go(event, before)}>
        <span aria-hidden="true">← </span>Previous: {PANEL_TITLES[before]}
      </Link> : <span />}
      {after ? <Link to={hrefFor(after)} replace className="panel-neighbours__link panel-neighbours__link--next" onClick={(event) => go(event, after)}>
        Next: {PANEL_TITLES[after]}<span aria-hidden="true"> →</span>
      </Link> : null}
    </nav>
  );
}
