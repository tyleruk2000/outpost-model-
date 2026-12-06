import type { ReactNode } from "react";
import "./workspace.css";

export type ReadingMode = "Learn" | "Explore" | "Inspect";
const purpose: Record<ReadingMode, string> = {
  Learn: "Start with what is happening and why, then follow the example into its numbers.",
  Explore: "Connect parts of the model to the information they receive and produce.",
  Inspect: "Read the detailed arrays and recorded measurements. Unavailable evidence stays labelled as unavailable.",
};

/**
 * Three ways to read one model. A screen may pass its own plain words for each mode
 * (`purposes`) and a line above them (`intro`). Every mode's words are shown beside its
 * button, so the choice is explained where it is made, not only after it.
 */
export function ReadingModes({ mode, change, purposes = purpose, intro }: {
  mode: ReadingMode; change: (mode: ReadingMode) => void;
  purposes?: Record<ReadingMode, ReactNode>; intro?: string;
}) {
  return <div className="reading-modes reading-modes--explained" role="group" aria-label="How to read this model">
    {intro ? <p className="learning-source">{intro}</p> : null}
    <ul className="reading-modes__list">
      {(["Learn", "Explore", "Inspect"] as const).map(value => <li key={value} className="reading-modes__mode">
        <button type="button" className="button" aria-pressed={mode === value} data-no-explain="view" onClick={() => change(value)}>{value}</button>
        <span className="learning-source">{purposes[value]}</span>
      </li>)}
    </ul>
  </div>;
}
