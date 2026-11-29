/**
 * The inside of "Reproduce this in Python" (`ReproduceThis`): the program for the
 * panel's state, how to run it, a copy button and what it prints. Loaded on first use.
 */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../api/client";
import type { Snippet, SnippetName, SnippetRequest } from "../api/types";
import { splitComment } from "./CodeExcerpt";
import { ExplainPanel } from "./ExplainPanel";
import { Empty, ErrorState, Loading } from "./StateViews";
import "./CodeExcerpt.css";

/** Keep requests for different panel inputs separate. */
function snippetQuery(name: SnippetName, request: SnippetRequest) {
  return {
    queryKey: ["snippets", name, request] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.post<Snippet>(`/api/snippets/${encodeURIComponent(name)}`, request, { signal }),
  };
}

type Copied = "idle" | "copied" | "failed";

export default function ReproduceBody({ name, request, emptyReason }: { name: SnippetName; request: SnippetRequest | null; emptyReason?: string }) {
  const query = useQuery({ ...snippetQuery(name, request ?? { run_id: "" }), enabled: request !== null });

  if (request === null) return <Empty title="Nothing to reproduce yet" hint={emptyReason} />;
  if (query.isPending) return <Loading label="Writing the snippet" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;

  return <Program key={query.data.code} snippet={query.data} />;
}

function Program({ snippet }: { snippet: Snippet }) {
  const [copied, setCopied] = useState<Copied>("idle");
  const lines = snippet.code.replace(/\n$/, "").split("\n");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(snippet.code);
      setCopied("copied");
    } catch {
      setCopied("failed");
    }
  };
  return (
    <div className="reproduce__content">
      <p className="reproduce__how">
        From the repository folder, start a fresh Python session with <code>cd server && uv run python</code>. Paste the program at the Python prompt and press Enter.
        To use Python's paste mode, press F3 before pasting, then press F3 again and press Enter.
      </p>
      <section className="code-excerpt" aria-label="The program">
        <header className="code-excerpt__header reproduce__header">
          <span className="code-excerpt__file">{snippet.name}.py</span>
          <span className="code-excerpt__line-ref">{lines.length} lines</span>
          <button type="button" className="button button--small reproduce__copy" onClick={() => void copy()}>
            Copy
          </button>
          <span className="reproduce__copied" role="status" aria-live="polite">
            {copied === "copied" ? "Copied" : copied === "failed" ? "Select the code and copy it manually. The browser could not copy it." : ""}
          </span>
        </header>
        <pre className="code-excerpt__body" tabIndex={0}>
          <code>
            {lines.map((line, index) => {
              const [text, comment] = splitComment(line);
              return (
                <span className="code-excerpt__row" key={index}>
                  <span className="code-excerpt__number" aria-hidden="true">
                    {index + 1}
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
      <p className="reproduce__expects">
        <strong>What it prints.</strong> {snippet.expects}
      </p>
      <ExplainPanel topic="reproduce" />
    </div>
  );
}
