import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { Excerpt, ExcerptName } from "../api/types";
import { SourceListing, sourceLineCount } from "./SourceCode";
import { ErrorState, Loading } from "./StateViews";

export function excerptQuery(name: ExcerptName) {
  return {
    queryKey: ["source", name] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Excerpt>(`/api/source/${encodeURIComponent(name)}`, { signal }),
    staleTime: Infinity,
  };
}

export function CodeExcerpt({ name, highlightLine, disclosureTitle }: { name: ExcerptName; highlightLine?: number; disclosureTitle?: string }) {
  const query = useQuery(excerptQuery(name));
  const excerpt = query.isSuccess ? query.data : undefined;
  const count = excerpt ? sourceLineCount(excerpt.code) : 0;
  const marked = excerpt && highlightLine !== undefined && (excerpt.line_numbers
    ? excerpt.line_numbers.includes(highlightLine) : highlightLine >= excerpt.start_line && highlightLine < excerpt.start_line + count);
  const initiallyOpen = !disclosureTitle || !!marked;
  const details = useRef<HTMLDetailsElement>(null);
  const selection = `${name}:${highlightLine ?? "all"}`;
  const hasDisclosure = !!excerpt || highlightLine !== undefined;
  const [visibleSelection, setVisibleSelection] = useState<string | null>(null);
  useLayoutEffect(() => {
    if (!details.current) return;
    // Native activation changes .open before its queued toggle event. Set the
    // actual element on a step change, then mount the line in the visible pane.
    details.current.open = initiallyOpen;
    setVisibleSelection(initiallyOpen ? selection : null);
  }, [selection, initiallyOpen, hasDisclosure]);

  const feedback = query.isPending ? <Loading label="Loading the code" />
    : query.isError ? <ErrorState error={query.error} retry={() => void query.refetch()} /> : null;
  if (!hasDisclosure) return feedback;
  const title = disclosureTitle ? `Read the Python · ${disclosureTitle}` : `Read the ${name.replaceAll("_", " ")} code`;
  return <>
    <details className="source-disclosure" ref={details}
      onToggle={event => setVisibleSelection(event.currentTarget.open ? selection : null)}>
      <summary>
        {title}{excerpt && ` · ${count} ${count === 1 ? "line" : "lines"}`}
        {excerpt && <span className="source-disclosure__location">
          {excerpt.file.startsWith("server/modellab/") && "Python source on the lab machine · "}
          <span className="code-excerpt__file">{excerpt.file}</span>
        </span>}
      </summary>
      {visibleSelection === selection && excerpt && <section className="code-excerpt" aria-label={`${excerpt.file}, from line ${excerpt.start_line}`}>
        <header className="code-excerpt__header">
          <span>This is part of Model lab’s source.</span>
          <span className="code-excerpt__line-ref">from line {excerpt.start_line}{marked ? ` · line ${highlightLine} marked` : ""}</span>
        </header>
        <SourceListing source={excerpt.code} language="python" start={excerpt.start_line} lineNumbers={excerpt.line_numbers} selected={highlightLine} />
      </section>}
    </details>
    {feedback}
  </>;
}
