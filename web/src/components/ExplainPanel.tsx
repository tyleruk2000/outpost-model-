/**
 * "What you are looking at": the teaching text for one topic, and where in the code
 * it happens.
 */

import { useId } from "react";
import { type ExplainTopic, explain } from "../content/explain";
import { CodeExcerpt } from "./CodeExcerpt";
import { Markdown } from "./Markdown";
import "./ExplainPanel.css";

export function ExplainPanel({ topic }: { topic: ExplainTopic }) {
  const entry = explain[topic];
  const titleId = useId();
  return (
    <aside className="explain" aria-labelledby={titleId}>
      <p className="explain__eyebrow">What you are looking at</p>
      <h2 className="explain__title" id={titleId}>
        {entry.title}
      </h2>
      <div className="explain__body">
        <Markdown text={entry.body} />
      </div>
      {entry.excerpt ? (
        <div className="explain__code">
          <h3 className="explain__eyebrow">Where this happens in the code</h3>
          <CodeExcerpt name={entry.excerpt} />
        </div>
      ) : null}
    </aside>
  );
}
