/**
 * The question asked before an action that throws away something the person made: a
 * conversation, a reply still being written, results on this page. It follows the delete
 * question on a run's page (`features/runs/DeleteRun.tsx`): drawn in the page, never a
 * browser dialog; its heading takes focus before the browser paints; Escape or the keep
 * button closes it and gives focus back to whatever had it when the question opened.
 *
 * The caller says in `children` exactly what will be lost and passes the acting button as
 * `confirm`, linked to its own control entry; this component holds no action of its own.
 */

import { type KeyboardEvent, type ReactNode, useId, useLayoutEffect, useRef } from "react";
import "./AskFirst.css";

export interface AskFirstProps {
  /** The question, such as "Start a new conversation?". */
  title: string;
  /** What will be lost, and how to keep it if that is possible. */
  children: ReactNode;
  /** The button that goes ahead, rendered by the caller with its control entry. */
  confirm: ReactNode;
  /** Closes the question without doing anything. */
  onKeep: () => void;
  /** The keep button's words; "Keep it" by default. */
  keepLabel?: string;
}

export function AskFirst({ title, children, confirm, onKeep, keepLabel = "Keep it" }: AskFirstProps) {
  const titleId = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  // Whatever had focus when the question opened gets it back when the person keeps their work.
  const opener = useRef<Element | null>(null);
  useLayoutEffect(() => {
    opener.current = document.activeElement;
    heading.current?.focus();
  }, []);
  const keep = () => {
    const back = opener.current;
    onKeep();
    if (back instanceof HTMLElement && back.isConnected) back.focus();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape") {
      event.preventDefault();
      keep();
    }
  };
  return <div className="ask-first" role="group" aria-labelledby={titleId} onKeyDown={onKeyDown}>
    <h3 className="ask-first__title" id={titleId} tabIndex={-1} ref={heading}>{title}</h3>
    <div className="ask-first__body">{children}</div>
    <div className="ask-first__buttons">
      {confirm}
      <button type="button" className="button" data-no-explain="disclosure" onClick={keep}>{keepLabel}</button>
    </div>
  </div>;
}
