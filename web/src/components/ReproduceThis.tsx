/**
 * "Reproduce this in Python": a disclosure under a panel that, once opened, fetches a
 * short program (`POST /api/snippets/{name}`) printing the numbers the panel shows,
 * for the panel's current state: its run, step, prompt, token, layer, head and
 * settings. Nothing is asked for until it is opened; while it stays open, a new state
 * fetches a new program. The program, its copy button and its expected output live
 * in a chunk of their own (`ReproduceBody`), loaded on the first opening.
 */

import { lazy, Suspense, useId, useState } from "react";
import type { SnippetName, SnippetRequest, Token } from "../api/types";
import { Loading } from "./StateViews";
import "./ReproduceThis.css";

const ReproduceBody = lazy(() => import("./ReproduceBody"));

/** The exact tokens inspected, including the context cut a long prompt has already undergone. */
export function snippetPrompt(
  inputs: { runId: string; step: number },
  tokens: Token[],
  extra: Omit<SnippetRequest, "run_id" | "step" | "text" | "ids"> = {},
): SnippetRequest {
  return { run_id: inputs.runId, step: inputs.step, ids: tokens.map((token) => token.id), ...extra };
}

export function PythonForGpt() {
  return <p className="note">A Python program for this panel is available for the lab’s hand-written GPT.</p>;
}

export interface ReproduceThisProps {
  name: SnippetName;
  label?: string;
  /** The panel's current state; null while there is nothing to reproduce yet (said when opened). */
  request: SnippetRequest | null;
  /** Why there is nothing to reproduce, when `request` is null. */
  emptyReason?: string;
}

export function ReproduceThis({ name, request, emptyReason, label = "Reproduce this in Python" }: ReproduceThisProps) {
  const [open, setOpen] = useState(false);
  const bodyId = useId();
  return (
    <div className="reproduce">
      <button type="button" className="reproduce__toggle" aria-expanded={open} aria-controls={bodyId} onClick={() => setOpen((was) => !was)}>
        <span className="reproduce__marker" aria-hidden="true">
          {open ? "▾" : "▸"}
        </span>
        {label}
      </button>
      <div id={bodyId} className="reproduce__body" hidden={!open}>
        {open ? (
          <Suspense fallback={<Loading label="Loading the snippet" />}>
            <ReproduceBody name={name} request={request} emptyReason={emptyReason} />
          </Suspense>
        ) : null}
      </div>
    </div>
  );
}
