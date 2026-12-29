/**
 * What a screen shows while it waits, when it has nothing to show, and when something
 * went wrong. Every screen uses all three.
 */

import type { ReactNode } from "react";
import { ApiError } from "../api/client";
import { Explained } from "./ControlHelp";
import "./StateViews.css";

/** A quiet placeholder while data loads; announced to screen readers. */
export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="state state--loading" role="status" aria-live="polite">
      <span className="state__pulse" aria-hidden="true" />
      <span>{label}…</span>
    </div>
  );
}

export interface EmptyProps {
  title: string;
  hint?: ReactNode;
  action?: ReactNode;
}

/** Nothing here yet: says what is missing and how to make it. */
export function Empty({ title, hint, action }: EmptyProps) {
  return (
    <div className="state state--empty">
      <h2 className="state__title">{title}</h2>
      {hint ? <p className="state__hint">{hint}</p> : null}
      {action ? <div className="state__action">{action}</div> : null}
    </div>
  );
}

export interface ErrorStateProps {
  error: unknown;
  /** Offer to try the failed request again. */
  retry?: () => void;
  /** The error's hint as the screen shows it (for example with a command it names set as code); the error's own hint when absent. */
  hint?: ReactNode;
}

/** What went wrong and, for the lab's own errors, what to do about it. */
export function ErrorState({ error, retry, hint: shownHint }: ErrorStateProps) {
  const message = error instanceof Error ? error.message : "Something went wrong.";
  const hint = shownHint ?? (error instanceof ApiError ? error.hint : null);
  const code = error instanceof ApiError ? error.code : null;
  return (
    <div className="state state--error" role="alert" aria-live="assertive">
      <p className="state__message">{message}</p>
      {hint ? <p className="state__hint">{hint}</p> : null}
      <div className="state__footer">
        {code ? <code className="state__code">{code}</code> : null}
        {retry ? (
          <Explained action="components.error.retry">
            {control => <button type="button" className="button button--small" {...control} onClick={retry}>
              Try again
            </button>}
          </Explained>
        ) : null}
      </div>
    </div>
  );
}
