/** One stage of the model on the Explore screen: its heading, what it shows, and its teaching text. */

import { type ReactNode, useId } from "react";
import { ExplainPanel } from "../../components/ExplainPanel";
import type { InspectResult } from "../../api/types";
import type { ExplainTopic } from "../../content/explain";
import type { PromptInputs } from "./queries";
import type { Section } from "./state";

/** What every panel is given: the prompt it is about, its tokens and the chosen one. */
export interface StageProps {
  inputs: PromptInputs;
  /** The chosen token's index. */
  position: number;
  /** The prompt's tokens and the model's shape. */
  result: InspectResult;
  onSelectPosition: (position: number) => void;
}

export function sectionId(section: Section): string {
  return `explore-${section}`;
}

export interface PanelProps {
  section: Section;
  title: string;
  /** What the panel shows, in a sentence. */
  lede: ReactNode;
  topics: ExplainTopic[];
  children: ReactNode;
}

export function Panel({ section, title, lede, topics, children }: PanelProps) {
  const headingId = useId();
  return (
    <section id={sectionId(section)} className="explore-panel" aria-labelledby={headingId} data-section={section}>
      <header className="explore-panel__header">
        <h2 className="explore-panel__title" id={headingId}>
          {title}
        </h2>
        <p className="explore-panel__lede">{lede}</p>
      </header>
      <div className="explore-panel__body">{children}</div>
      <div className="explain-pair">
        {topics.map((topic) => (
          <ExplainPanel key={topic} topic={topic} />
        ))}
      </div>
    </section>
  );
}
