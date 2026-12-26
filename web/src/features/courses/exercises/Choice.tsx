/**
 * Choose one, or choose several: options as buttons that stay pressed (Tab or the arrow
 * keys between them, Enter or Space to choose), then Check. The feedback explains the
 * option chosen, or each option judged wrongly, never only "wrong".
 */
import { type FormEvent, type KeyboardEvent, useRef, useState } from "react";
import type { Option } from "../../../content/courses/types";
import { CheckButton, Feedback, Hint, type ExerciseContext } from "./shared";

/** Arrow keys move between the options of one group, as in a list of choices. */
export function moveBetween(event: KeyboardEvent<HTMLElement>) {
  const keys: Record<string, number> = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
  const delta = keys[event.key];
  if (!delta) return;
  const buttons = [...(event.currentTarget.querySelectorAll<HTMLButtonElement>("[data-option]"))];
  const at = buttons.indexOf(document.activeElement as HTMLButtonElement);
  if (at < 0) return;
  event.preventDefault();
  buttons[(at + delta + buttons.length) % buttons.length]!.focus();
}

export function Choice({ several, options, context }: {
  several: boolean; options: readonly Option[]; context: ExerciseContext;
}) {
  const [picked, setPicked] = useState<ReadonlySet<number>>(new Set());
  const [checked, setChecked] = useState<{ picks: ReadonlySet<number>; attempt: number } | null>(null);
  const attempts = useRef(0);
  const toggle = (index: number) => {
    setChecked(null);
    setPicked(current => {
      if (!several) return new Set([index]);
      const next = new Set(current);
      if (next.has(index)) next.delete(index); else next.add(index);
      return next;
    });
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (picked.size === 0) return;
    attempts.current += 1;
    const right = options.every((option, index) => option.right === picked.has(index));
    setChecked({ picks: picked, attempt: attempts.current });
    context.record(right ? "right" : "wrong");
  };
  const verdict = checked && options.every((option, index) => option.right === checked.picks.has(index)) ? "right" : "wrong";
  const misjudged = checked ? options.map((option, index) => ({ option, index })).filter(({ option, index }) => option.right !== checked.picks.has(index)) : [];
  return <form className="course-exercise" onSubmit={submit}>
    <p className="course-exercise__prompt">{context.gloss("prompt")}</p>
    {several && <p className="course-exercise__how">Choose every one that is true.</p>}
    <div className="course-options" role="group" aria-label={several ? "Options: choose every one that is true" : "Options: choose one"} onKeyDown={moveBetween}>
      {options.map((option, index) => <button key={option.text} type="button" className="course-option selectable" data-option="" data-no-explain="selection"
        aria-pressed={picked.has(index)} onClick={() => toggle(index)}>
        <span className="course-option__box" aria-hidden="true">{several ? (picked.has(index) ? "☑" : "☐") : (picked.has(index) ? "◉" : "○")}</span>
        <span>{option.text}</span>
      </button>)}
    </div>
    <div className="course-exercise__actions">
      <CheckButton disabled={picked.size === 0} />
      {picked.size === 0 && <span className="course-exercise__note">{several ? "Choose at least one first." : "Choose an option first."}</span>}
    </div>
    <Hint>{context.gloss("hint")}</Hint>
    {checked && <Feedback verdict={verdict} attempt={checked.attempt} recordError={context.recordError} retryRecord={context.retryRecord} next={context.next}
      title={verdict === "right" ? "Right" : several ? `Not quite: ${options.length - misjudged.length} of ${options.length} judged right` : "Not quite"}>
      {several
        ? <ul className="course-feedback__list">
          {(verdict === "right" ? options.map((option, index) => ({ option, index })).filter(({ option }) => option.right) : misjudged).map(({ option, index }) =>
            <li key={option.text}><strong>{verdict === "right" ? `“${option.text}”` : checked.picks.has(index) ? `You chose “${option.text}”.` : `You left out “${option.text}”.`}</strong>{" "}
              {context.gloss(`option.${index}.why`)}</li>)}
        </ul>
        : [...checked.picks].map(index => <p key={index}>{context.gloss(`option.${index}.why`)}</p>)}
      {verdict === "wrong" && <p className="course-feedback__again">Change your choice and check again.</p>}
    </Feedback>}
  </form>;
}
