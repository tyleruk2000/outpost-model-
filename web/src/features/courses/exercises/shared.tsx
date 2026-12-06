/**
 * Pieces every exercise shares: the hint one action away, the feedback that takes focus
 * when it appears (before paint, so the next Tab reaches Next), and the Check button.
 */
import { type ReactNode, type Ref, useId, useLayoutEffect, useRef, useState } from "react";
import { Explained } from "../../../components/ControlHelp";
import type { ApiError } from "../../../api/client";

export type Verdict = "right" | "wrong" | "info";

/** What an exercise is given by the step around it. */
export interface ExerciseContext {
  /** A string of the step's content by its key, with the step's glossary links in it. */
  gloss: (key: string) => ReactNode;
  /** Record the answer on the server (right, wrong, or done). */
  record: (result: "right" | "wrong" | "done") => void;
  /** The last record failed. */
  recordError: ApiError | Error | null;
  retryRecord: () => void;
  /** The way on once the step is complete: shown inside the feedback, so it is the next stop after it. */
  next?: ReactNode;
}

export function Hint({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return <div className="course-hint">
    <button type="button" className="button button--small" aria-expanded={open} aria-controls={id} data-no-explain="disclosure"
      onClick={() => setOpen(value => !value)}>{open ? "Hide the hint" : "Show a hint"}</button>
    <p id={id} hidden={!open} className="course-hint__text">{children}</p>
  </div>;
}

/**
 * The answer's feedback: a word that says right or not (never colour alone), then why.
 * It takes focus each time `attempt` changes, before the browser paints.
 */
export function Feedback({ verdict, title, attempt, children, recordError, retryRecord, next }: {
  verdict: Verdict; title: string; attempt: number; children: ReactNode;
  recordError?: ApiError | Error | null; retryRecord?: () => void; next?: ReactNode;
}) {
  const box = useRef<HTMLDivElement>(null);
  const titleId = useId();
  useLayoutEffect(() => { box.current?.focus(); }, [attempt]);
  return <div ref={box} className="course-feedback" data-verdict={verdict} tabIndex={-1} role="group" aria-labelledby={titleId}>
    <p id={titleId} className="course-feedback__title">
      <span className="course-feedback__mark" aria-hidden="true">{verdict === "right" ? "✓" : verdict === "wrong" ? "✗" : "→"}</span> {title}
    </p>
    <div className="course-feedback__body">{children}</div>
    {recordError ? <p className="course-feedback__save" role="alert">
      Your answer was checked here, but the lab could not save it: {recordError.message}{" "}
      {retryRecord ? <Explained action="courses.exercise.save_again">
        {control => <button {...control} type="button" className="button button--small" onClick={retryRecord}>Save it again</button>}
      </Explained> : null}
    </p> : null}
    {verdict !== "wrong" && next ? <p className="course-feedback__next">{next}</p> : null}
  </div>;
}

/** The exercise's one primary button. Enter in a blank presses it too (the exercise is a form). */
export function CheckButton({ disabled, buttonRef }: { disabled?: boolean; buttonRef?: Ref<HTMLButtonElement> }) {
  return <Explained action="courses.exercise.check">
    {control => <button {...control} ref={buttonRef} type="submit" className="button button--primary" disabled={disabled}>Check</button>}
  </Explained>;
}
