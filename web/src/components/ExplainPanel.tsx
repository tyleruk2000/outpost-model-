/**
 * "What you are looking at": the teaching text for one topic, and where in the code
 * it happens. The text is loaded the first time its topic is shown (see
 * `content/explain.ts`), so the panel has a loading and an error state of its own.
 */

import { useQuery } from "@tanstack/react-query";
import { useId } from "react";
import { Link } from "react-router";
import { type ExplainTopic, explainQuery } from "../content/explain";
import { explainGuides } from "../content/explainGuides";
import { CodeExcerpt } from "./CodeExcerpt";
import { Markdown } from "./Markdown";
import { ErrorState, Loading } from "./StateViews";
import "./ExplainPanel.css";

/** A topic's title, once its text has loaded (null until then), for links that name it. */
export function useExplainTitle(topic: ExplainTopic): string | null {
  return useQuery(explainQuery(topic)).data?.title ?? null;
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
          <div className="explain__body">
            <Markdown text={entry.body} />
          </div>
          {entry.excerpt ? (
            <div className="explain__code">
              <h3 className="explain__eyebrow">Where this happens in the code</h3>
              <CodeExcerpt name={entry.excerpt} />
            </div>
          ) : null}
        </>
      ) : null}
      <p><Link to={guide.href}>{guide.label}</Link></p>
    </aside>
  );
}
