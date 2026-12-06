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
    <figcaption><strong id={heading}>Where this fits</strong> {context.trigger}</figcaption>
    <ol className="explain-flow__path">
      <li className="explain-flow__input"><strong>Input</strong><p>{context.input}</p></li>
      <li className="explain-flow__operation"><strong>Operation</strong><p>{context.operation}</p></li>
      <li className="explain-flow__output"><strong>Output</strong><p>{context.output}</p></li>
    </ol>
    <p className="explain-flow__next"><strong>Next</strong> {context.next}</p>
    {note && <p>{note}</p>}
  </figure>;
}

function ExplanationText({ body, context }: { body: string; context?: ExcerptContext | undefined }) {
  // Only shorten plain prose. Keep a Markdown opening paragraph intact so
  // code, emphasis and links cannot be cut across a disclosure.
  const [opening] = body.split(/\n\s*\n/, 1);
  const plain = opening && !/[*_`\[\]<>~\\]/.test(opening);
  const lead = !context && opening && !/^(?:- |\d+\. )/.test(opening)
    ? (plain && opening.match(/^.*?[.!?](?=\s|$)/)?.[0]) || opening
    : "";
  const depth = body.slice(lead.length).trimStart();
  return <>
    {lead && <div className="explain__body"><Markdown text={lead} /></div>}
    {depth && <details className="explain__details">
      <summary>{context ? "Read the explanation and worked example" : "Read the full explanation"}</summary>
      <div className="explain__body">
        <Markdown text={depth} />
        {context && <>
          <h3>Illustrative example</h3>
          <Markdown text={context.example} />
          <p><strong>Where the code runs.</strong> {context.location}</p>
          <div className="explain-flow__links">
            <Link to="/map">See the application map</Link>
            <Link to="/guides/the-stack#where-the-code-lives">Find your way around the project folders</Link>
          </div>
        </>}
      </div>
    </details>}
  </>;
}

/**
 * `fitted` lets a screen restate where the topic's operation fits for what the person
 * has actually chosen (the sources added, say), in the diagram and the worked example;
 * it replaces only the fields it names.
 */
export function ExplainPanel({ topic, fitted }: { topic: ExplainTopic; fitted?: Partial<Pick<ExcerptContext, "trigger" | "input" | "operation" | "example">> | undefined }) {
  const query = useQuery(explainQuery(topic));
  const titleId = useId();
  const entry = query.data;
  const context = entry?.context && fitted ? { ...entry.context, ...fitted } : entry?.context;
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
          <div className="explain__header">
            <h2 className="explain__title" id={titleId}>{entry.title}</h2>
            <Link to={guide.href}>{guide.label}</Link>
          </div>
          {context && <ContextDiagram context={context} note={entry.contextNote} />}
          <ExplanationText key={topic} body={entry.body} context={context} />
          {entry.excerpt && entry.context &&
            <CodeExcerpt name={entry.excerpt} disclosureTitle={entry.context.title} />
          }
        </>
      ) : null}
    </aside>
  );
}
