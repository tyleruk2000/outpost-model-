/**
 * A marked region of the lab's own code (`# [excerpt: NAME]` in the server), shown
 * with its file and line numbers so it can be found in the repository.
 *
 * `highlightLine`, a line number in the file (as the walkthrough's steps give it),
 * marks that line and scrolls it into the middle of the code box, without moving
 * the page. Line `start_line + i` is the excerpt's `i`th line, as the numbers beside
 * the code say.
 */

import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useRef } from "react";
import { api } from "../api/client";
import type { Excerpt, ExcerptName } from "../api/types";
import { ErrorState, Loading } from "./StateViews";
import "./CodeExcerpt.css";

export function excerptQuery(name: ExcerptName) {
  return {
    queryKey: ["source", name] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Excerpt>(`/api/source/${encodeURIComponent(name)}`, { signal }),
    // The code does not change while the app runs.
    staleTime: Infinity,
  };
}

/** Split a line of Python into its code and its trailing `#` comment, ignoring `#` inside strings. */
export function splitComment(line: string): [code: string, comment: string] {
  let quote: string | null = null;
  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    if (quote) {
      if (char === "\\") i++;
      else if (char === quote) quote = null;
    } else if (char === '"' || char === "'") {
      quote = char;
    } else if (char === "#") {
      return [line.slice(0, i), line.slice(i)];
    }
  }
  return [line, ""];
}

export function CodeExcerpt({ name, highlightLine }: { name: ExcerptName; highlightLine?: number }) {
  const query = useQuery(excerptQuery(name));
  const bodyRef = useRef<HTMLPreElement>(null);
  const loaded = query.isSuccess;
  // Scroll the code box only (never the page): the marked line to its middle.
  useLayoutEffect(() => {
    const body = bodyRef.current;
    const row = body?.querySelector<HTMLElement>('[aria-current="true"]');
    if (!body || !row) return;
    body.scrollTop = Math.max(0, row.offsetTop - body.offsetTop - body.clientHeight / 2 + row.offsetHeight / 2);
  }, [highlightLine, loaded, name]);
  if (query.isPending) return <Loading label="Loading the code" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;

  const { file, start_line: start, code } = query.data;
  const lines = code.split("\n");
  const marked = highlightLine !== undefined && highlightLine >= start && highlightLine < start + lines.length;
  return (
    <section className="code-excerpt" aria-label={`${file}, from line ${start}`}>
      <header className="code-excerpt__header">
        <span className="code-excerpt__file" title={file}>
          {file}
        </span>
        <span className="code-excerpt__line-ref">
          from line {start}
          {marked ? ` · line ${highlightLine} marked` : ""}
        </span>
      </header>
      <pre className="code-excerpt__body" tabIndex={0} ref={bodyRef}>
        <code>
          {lines.map((line, index) => {
            const [text, comment] = splitComment(line);
            return (
              <span
                className={start + index === highlightLine ? "code-excerpt__row code-excerpt__row--marked" : "code-excerpt__row"}
                aria-current={start + index === highlightLine ? "true" : undefined}
                key={index}
              >
                <span className="code-excerpt__number" aria-hidden="true">
                  {start + index}
                </span>
                <span className="code-excerpt__text">
                  {text}
                  {comment ? <span className="code-excerpt__comment">{comment}</span> : null}
                </span>
              </span>
            );
          })}
        </code>
      </pre>
    </section>
  );
}
