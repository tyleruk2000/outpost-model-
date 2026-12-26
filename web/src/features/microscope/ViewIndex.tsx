/**
 * The microscope's views as an index: grouped by the question each answers, each a
 * link to its address with one line on what it shows, the open one marked. It replaces
 * a row of nine look-alike buttons, so a newcomer can see the choices and what each
 * shows before opening one. The longer description of the open view stays under it.
 * On a narrow screen the index folds into one button that names the open view.
 */

import { useId, useState } from "react";
import { Link } from "react-router";
import type { MicroscopeRoute } from "./paths";

type View = NonNullable<MicroscopeRoute["view"]>;
export type ViewKey = View | "stages";

/** The views, grouped by the question each answers, in the order offered. */
export const VIEW_GROUPS: { question: string; views: ViewKey[] }[] = [
  { question: "Start here", views: ["stages"] },
  { question: "How is it built?", views: ["architecture", "tensors"] },
  { question: "What did it learn from?", views: ["targets", "token-frequencies"] },
  { question: "What has it learned?", views: ["embeddings", "prompt"] },
  { question: "How did training go?", views: ["metrics", "debugger"] },
];

export const VIEW_TITLES: Record<ViewKey, string> = {
  stages: "Model stages",
  architecture: "Architecture",
  tensors: "Saved tensors",
  targets: "Training data and targets",
  "token-frequencies": "Token frequencies",
  embeddings: "Embedding maps",
  prompt: "Prompt inspector",
  metrics: "Training measurements",
  debugger: "Training debugger",
};

/** What each view shows, in one line for the index. */
export const VIEW_LINES: Record<ViewKey, string> = {
  stages: "Nine stages, from saved text to a weight update.",
  architecture: "Its layers and parts, with their sizes.",
  tensors: "The saved weights, one table of numbers at a time.",
  targets: "Training text and the next token to predict.",
  "token-frequencies": "How often each token appears in the run's text.",
  embeddings: "Each token's numbers as a dot on a map.",
  prompt: "Your own text run through this save.",
  metrics: "Loss and other readings around this save.",
  debugger: "One training update replayed, stage by stage.",
};

export function MicroscopeViewIndex({ view, searchFor }: {
  /** The view open; undefined for Model stages. */
  view: View | undefined;
  /** The address's search for a view. */
  searchFor: (view: View | undefined) => string;
}) {
  const id = useId();
  const [unfolded, setUnfolded] = useState(false);
  const open: ViewKey = view ?? "stages";
  const order = VIEW_GROUPS.flatMap((group) => group.views);
  return <nav className={unfolded ? "microscope-index microscope-index--open" : "microscope-index"} aria-label="Microscope views">
    <button type="button" className="microscope-index__toggle" aria-expanded={unfolded} onClick={() => setUnfolded((was) => !was)}>
      {`View ${order.indexOf(open) + 1} of ${order.length}: ${VIEW_TITLES[open]}`}
      <span aria-hidden="true">{unfolded ? "▴" : "▾"}</span>
    </button>
    {VIEW_GROUPS.map((group, groupIndex) => {
      const questionId = `${id}-q${groupIndex}`;
      return <div key={group.question} className="microscope-index__group">
        <p className="microscope-index__question" id={questionId}>{group.question}</p>
        <ul className="microscope-index__list" aria-labelledby={questionId}>
          {group.views.map((key) => {
            const lineId = `${id}-${key}`;
            return <li key={key}>
              <Link className="microscope-index__link selectable" to={{ search: searchFor(key === "stages" ? undefined : key) }}
                aria-current={open === key ? "page" : undefined} aria-label={VIEW_TITLES[key]} aria-describedby={lineId}
                onClick={() => setUnfolded(false)}>
                <span className="microscope-index__title">{VIEW_TITLES[key]}</span>
                <span className="microscope-index__line" id={lineId}>{VIEW_LINES[key]}</span>
              </Link>
            </li>;
          })}
        </ul>
      </div>;
    })}
  </nav>;
}
