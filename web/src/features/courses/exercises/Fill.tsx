/**
 * Fill the blank: a number (checked within a stated tolerance) or a word (any accepted
 * spelling). Enter checks. A computed answer is worked out by the lab from the person's
 * own tokeniser or run; while it loads, or when the lab has nothing to compute it from,
 * the step says so.
 */
import { type FormEvent, useId, useRef, useState } from "react";
import { Link } from "react-router";
import type { Answer } from "../../../content/courses/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { formatAnswer, parseNumber, useComputed } from "../compute";
import { TOKENISER_TYPES, type CourseLab } from "../labData";
import { CheckButton, Feedback, Hint, type ExerciseContext } from "./shared";

/** `lab`: when the lesson names a tokeniser the lab lacks, the step says which (`CourseLab.tokeniserWanted`). */
export function Missing({ need, makeHref, lab }: { need: "tokeniser" | "run"; makeHref: string | undefined; lab?: CourseLab | undefined }) {
  const wanted = need === "tokeniser" ? lab?.tokeniserWanted : undefined;
  return <p className="course-missing">
    {wanted
      ? `This lesson reads a ${TOKENISER_TYPES[wanted.type] ?? wanted.type} tokeniser with a vocabulary of ${wanted.vocab_size.toLocaleString("en-GB")}, the one its course has you make, and the lab holds no ready tokeniser of that kind and size. Another kind numbers its pieces differently, so this step does not use one.`
      : `This step uses your own ${need === "run" ? "trained model" : "tokeniser"}, and the lab has none yet.`}{" "}
    {makeHref ? <Link to={makeHref}>Go to the step that makes one</Link> : null}
  </p>;
}

export function Fill({ answer, lab, makeHref, context }: {
  answer: Answer; lab: CourseLab | undefined; makeHref: Record<"tokeniser" | "run", string | undefined>; context: ExerciseContext;
}) {
  const [text, setText] = useState("");
  const [checked, setChecked] = useState<{ given: string; attempt: number; right: boolean; direction?: "high" | "low" } | null>(null);
  const [shown, setShown] = useState(false);
  const attempts = useRef(0);
  const unitId = useId();
  const computed = useComputed(answer.kind === "computed" ? answer.compute : undefined, lab);
  const expected = answer.kind === "number" ? answer.value : answer.kind === "computed" ? computed.query.data?.value : undefined;
  const numeric = answer.kind !== "word";
  const tolerance = answer.kind === "word" ? 0 : answer.tolerance;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    attempts.current += 1;
    let right: boolean;
    let direction: "high" | "low" | undefined;
    if (answer.kind === "word") {
      right = answer.accept.some(word => word.toLowerCase() === text.trim().toLowerCase());
    } else {
      const given = parseNumber(text);
      if (given === null || expected === undefined) return;
      right = Math.abs(given - expected) <= tolerance + Number.EPSILON * Math.abs(expected);
      if (!right) direction = given > expected ? "high" : "low";
    }
    setChecked({ given: text, attempt: attempts.current, right, ...(direction ? { direction } : {}) });
    setShown(false);
    context.record(right ? "right" : "wrong");
  };

  if (computed.missing) return <div className="course-exercise"><p className="course-exercise__prompt">{context.gloss("prompt")}</p><Missing need={computed.missing} makeHref={makeHref[computed.missing]} lab={lab} /></div>;
  if (answer.kind === "computed" && computed.query.isError) return <div className="course-exercise"><p className="course-exercise__prompt">{context.gloss("prompt")}</p>
    <ErrorState error={computed.query.error} retry={() => void computed.query.refetch()} /></div>;
  const ready = !numeric || expected !== undefined;
  const parsed = numeric ? parseNumber(text) : null;
  const unit = answer.kind === "word" ? undefined : answer.unit;
  const answerText = answer.kind === "word" ? answer.accept[0]! : expected === undefined ? "" : formatAnswer(expected);
  return <form className="course-exercise" onSubmit={submit}>
    <p className="course-exercise__prompt">{context.gloss("prompt")}</p>
    {!ready && <Loading label="Working out the answer from your lab" />}
    <div className="course-fill">
      <Explained id="courses.exercise.answer">
        {control => <div className="course-fill__row">
          <label className="field course-fill__field">
            <span className="field__label">Your answer</span>
            <input {...control} className="field__input course-fill__input" type="text" inputMode={numeric ? "decimal" : "text"} autoComplete="off"
              spellCheck={false} maxLength={40} value={text} onChange={event => { setText(event.target.value); setChecked(null); }}
              aria-describedby={`${control["aria-describedby"]}${unit ? ` ${unitId}` : ""}`} />
          </label>
          {unit ? <span id={unitId} className="course-fill__unit">{unit}</span> : null}
        </div>}
      </Explained>
    </div>
    {numeric && text.trim() !== "" && parsed === null && <p className="course-exercise__note" role="status">Type a number, such as 12, 0.25 or 1/300.</p>}
    {answer.kind !== "word" && tolerance > 0 && <p className="course-exercise__note">Within {formatAnswer(tolerance)} counts as right.</p>}
    <div className="course-exercise__actions"><CheckButton disabled={!ready || text.trim() === "" || (numeric && parsed === null)} /></div>
    <Hint>{context.gloss("hint")}</Hint>
    {checked && <Feedback verdict={checked.right ? "right" : "wrong"} attempt={checked.attempt} recordError={context.recordError} retryRecord={context.retryRecord} next={context.next}
      title={checked.right ? `Right: ${answerText}${unit ? ` ${unit}` : ""}` : checked.direction ? `Not quite: ${checked.given.trim()} is too ${checked.direction}` : "Not quite"}>
      {checked.right ? <>
        <p>{context.gloss("why")}</p>
        {answer.kind === "computed" && computed.query.data && <p className="course-feedback__source">Worked out just now from {computed.query.data.source}.</p>}
      </> : <>
        <p className="course-feedback__again">Try again, or see the answer.</p>
        <button type="button" className="button button--small" aria-expanded={shown} data-no-explain="disclosure" onClick={() => setShown(value => !value)}>
          {shown ? "Hide the answer" : "Show the answer"}</button>
        {shown && <><p><strong>{answerText}{unit ? ` ${unit}` : ""}.</strong> {context.gloss("why")}</p>
          {answer.kind === "computed" && computed.query.data && <p className="course-feedback__source">Worked out just now from {computed.query.data.source}.</p>}</>}
      </>}
    </Feedback>}
  </form>;
}
