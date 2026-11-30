/**
 * "What you are looking at": the teaching text for one topic, and where in the code
 * it happens. The text is loaded the first time its topic is shown (see
 * `content/explain.ts`), so the panel has a loading and an error state of its own.
 */

import { useQuery } from "@tanstack/react-query";
import { useId } from "react";
import { Link } from "react-router";
import { type ExplainTopic, explainQuery } from "../content/explain";
import type { ExcerptContext } from "../content/explain/contexts";
import { explainGuides } from "../content/explainGuides";
import { CodeExcerpt } from "./CodeExcerpt";
import { Markdown } from "./Markdown";
import { ErrorState, Loading } from "./StateViews";
import "./ExplainPanel.css";

/** A topic's title, once its text has loaded (null until then), for links that name it. */
export function useExplainTitle(topic: ExplainTopic): string | null {
  return useQuery(explainQuery(topic)).data?.title ?? null;
}

function ContextDiagram({ context, note }: { context: ExcerptContext; note?: string }) {
  const heading = useId();
  return <figure className="explain-flow" aria-labelledby={heading}>
    <figcaption id={heading}>Where this fits</figcaption>
    <p>{context.trigger}</p>
    <ol className="explain-flow__path">
      <li className="explain-flow__input"><strong>Input</strong><p>{context.input}</p></li>
      <li className="explain-flow__operation"><strong>{context.location}</strong><p>{context.operation}</p></li>
      <li className="explain-flow__output"><strong>Output</strong><p>{context.output}</p></li>
    </ol>
    <p><strong>What uses it next. </strong>{context.next}</p>
    {note && <p>{note}</p>}
    <div className="explain-flow__links">
      <Link to="/map">See the application map</Link>
      <Link to="/guides/the-stack#where-the-code-lives">Find your way around the project folders</Link>
    </div>
  </figure>;
}

export function ExplainPanel({ topic }: { topic: ExplainTopic }) {
  const query = useQuery(explainQuery(topic));
  const titleId = useId();
  const entry = query.data;
  const guide = explainGuides[topic];
  return (
    <aside className="explain" aria-labelledby={titleId} aria-busy={query.isPending || undefined}>
      <p className="explain__eyebrow" id={entry ? undefined : titleId}>
        What you are looking at
      </p>
      {query.isError ? <ErrorState error={query.error} retry={() => void query.refetch()} /> : null}
      {/* A browser may keep a failed download of the text's file and fail the same way again. */}
      {query.isError && query.errorUpdateCount > 1 ? <p className="explain__body">It failed again: reload the page to fetch the text afresh.</p> : null}
      {query.isPending ? <Loading label="Loading the explanation" /> : null}
      {entry ? (
        <>
          <h2 className="explain__title" id={titleId}>
            {entry.title}
          </h2>
          <div className={entry.context ? "explain__layout explain__layout--context" : "explain__layout"}>
            <div className="explain__body">
              <Markdown text={entry.body} />
              <p><Link to={guide.href}>{guide.label}</Link></p>
            </div>
            {entry.context && <ContextDiagram context={entry.context} note={entry.contextNote} />}
          </div>
          {entry.excerpt && entry.context && <div className="explain__code">
            <div className="explain__example">
              <h3>Illustrative example</h3>
              <Markdown text={entry.context.example} />
            </div>
            <CodeExcerpt name={entry.excerpt} disclosureTitle={entry.context.title} />
          </div>}
        </>
      ) : null}
    </aside>
  );
}
