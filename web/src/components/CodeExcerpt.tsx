/**
 * A marked region of the lab's own code (`# [excerpt: NAME]` in the server), shown
 * with its file and line numbers so it can be found in the repository.
 */

import { useQuery } from "@tanstack/react-query";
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

export function CodeExcerpt({ name }: { name: ExcerptName }) {
  const query = useQuery(excerptQuery(name));
  if (query.isPending) return <Loading label="Loading the code" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;

  const { file, start_line: start, code } = query.data;
  const lines = code.split("\n");
  return (
    <section className="code-excerpt" aria-label={`${file}, from line ${start}`}>
      <header className="code-excerpt__header">
        <span className="code-excerpt__file">{file}</span>
        <span className="code-excerpt__line-ref">from line {start}</span>
      </header>
      <pre className="code-excerpt__body" tabIndex={0}>
        <code>
          {lines.map((line, index) => {
            const [text, comment] = splitComment(line);
            return (
              <span className="code-excerpt__row" key={index}>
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
