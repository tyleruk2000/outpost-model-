import { useId, useRef, useState, type ReactNode } from "react";
import "./ContextHelp.css";

/** Short, local reading beside a control or heading. Use context-help-row for an aligned label and button. */
export function ContextHelp({ term, children }: { term: string; children: ReactNode }) {
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);

  return <div className="context-help" onKeyDown={event => {
    if (event.key === "Escape" && open && !event.defaultPrevented) {
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
      button.current?.focus();
    }
  }}>
    <button ref={button} className="context-help__button" type="button" aria-label={`Help with ${term}`}
      aria-expanded={open} aria-controls={id} onClick={event => {
        event.currentTarget.focus();
        setOpen(previous => !previous);
      }}>
      <span aria-hidden="true">?</span>
    </button>
    <div id={id} role="region" aria-label={`About ${term}`} className="context-help__panel" hidden={!open}>
      {open && children}
    </div>
  </div>;
}
