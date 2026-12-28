/**
 * One step on one screen: its title (focused before paint when the step opens), a
 * sentence or two with glossary links at first use, a picture or live widget, and its
 * exercise with feedback. Records the step on the server: opening it moves "continue
 * where you left off" here, reading a step with no exercise completes it, and each
 * checked answer is saved as right or wrong.
 */
import { type ReactNode, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { GlossedText } from "../../components/GlossedText";
import { stepKind, type Course, type Lesson, type Source, type Step } from "../../content/courses/types";
import { stepStrings, termsByString } from "../../content/courses/strings";
import { stepKey, useRecordStep, type CourseProgress, type StepResult } from "./api";
import { Choice } from "./exercises/Choice";
import { DoIt } from "./exercises/DoIt";
import { Fill } from "./exercises/Fill";
import { Order } from "./exercises/Order";
import { Predict } from "./exercises/Predict";
import { Feedback, type ExerciseContext } from "./exercises/shared";
import type { CourseLab } from "./labData";
import { CourseWidget } from "./widgets";

export interface StepViewProps {
  course: Course;
  lesson: Lesson;
  step: Step;
  progress: CourseProgress | undefined;
  lab: { lab: CourseLab | undefined; pending: boolean; error: unknown; retry: () => void };
  makeHref: Record<"tokeniser" | "run", string | undefined>;
  /** In review, answers clear (or keep) the review mark, and opening a step moves nothing. */
  review?: boolean;
  /** What the heading says above the title ("Step 2 of 7"). */
  position: string;
  /** Back and Next. */
  footer: ReactNode;
  /** The link on from this step, repeated in the feedback once the step is complete. */
  next?: ReactNode;
}

export function StepView({ course, lesson, step, progress, lab, makeHref, review = false, position, footer, next }: StepViewProps) {
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => { heading.current?.focus(); }, [step.id, lesson.id]);
  const record = useRecordStep(course.id);
  const last = useRef<StepResult | null>(null);
  const kind = stepKind(step);
  const done = !!progress?.steps[stepKey(lesson.id, step.id)]?.done;

  const save = useCallback((result: StepResult) => {
    last.current = result;
    record.mutate({ lesson: lesson.id, step: step.id, result, ...(review ? { review: true } : {}) });
  }, [record, lesson.id, step.id, review]);

  // Opening the step: a step with nothing to answer is done when read; any other moves the place to continue from.
  const opened = useRef<string | null>(null);
  useEffect(() => {
    const key = stepKey(lesson.id, step.id);
    if (opened.current === key || review) return;
    opened.current = key;
    if (kind === "read") { if (!done) save("done"); } else save("seen");
  }, [lesson.id, step.id, kind, review, done, save]);

  const strings = useMemo(() => new Map(stepStrings(step).map(({ key, text }) => [key, text])), [step]);
  const terms = useMemo(() => termsByString(step), [step]);
  const gloss = useCallback((key: string) => <GlossedText text={strings.get(key) ?? ""} terms={terms.get(key) ?? []} />, [strings, terms]);
  const context: ExerciseContext = {
    gloss,
    record: result => save(result),
    recordError: last.current !== "seen" ? record.error : null,
    retryRecord: () => { if (last.current) save(last.current); },
    next,
  };

  const [tried, setTried] = useState(0);
  const onRan = useCallback(() => { setTried(count => count + 1); if (step.exercise?.kind === "try") save("done"); }, [save, step.exercise?.kind]);
  const exercise = step.exercise;
  const where = { courseId: course.id, lessonId: lesson.id, stepId: step.id };
  return <article className="course-step" aria-labelledby={`step-${step.id}`}>
    <p className="course-step__position">{position}{done ? <span className="course-step__done"> · done</span> : null}</p>
    <h2 id={`step-${step.id}`} ref={heading} tabIndex={-1} className="course-step__title">{step.title}</h2>
    <div className="course-step__text">{step.text.map((_, index) => <p key={index}>{gloss(`text.${index}`)}</p>)}</div>
    {step.sources && <StepSources sources={step.sources} />}
    {step.further && <p className="course-step__further">{gloss("further")} <Link to={step.further.href}>{step.further.label}</Link></p>}
    {step.widget && <CourseWidget widget={step.widget} lab={lab.lab} labState={lab} where={where} makeHref={makeHref} onRan={onRan} />}
    {exercise && (() => {
      switch (exercise.kind) {
        case "choose":
        case "several": return <Choice several={exercise.kind === "several"} options={exercise.options} context={context} />;
        case "order": return <Order items={exercise.items} context={context} />;
        case "fill": return <Fill answer={exercise.answer} lab={lab.lab} makeHref={makeHref} context={context} />;
        case "predict": return <Predict reveal={exercise.reveal} {...(exercise.options ? { options: exercise.options } : {})} lab={lab.lab} makeHref={makeHref} context={context} />;
        case "doit": return <DoIt {...where} go={exercise.go} done={done} fresh={exercise.fresh === true} context={context} />;
        case "try": return <div className="course-exercise">
          <p className="course-exercise__prompt">{gloss("prompt")}</p>
          {tried > 0 ? <Feedback verdict="right" title="Done" attempt={tried} recordError={context.recordError} retryRecord={context.retryRecord} next={context.next}><p>{gloss("afterwards")}</p></Feedback>
            : done ? <p className="course-exercise__note">Done earlier. You can run it again.</p> : null}
        </div>;
      }
    })()}
    <nav className="course-step__footer" aria-label="Steps">{footer}</nav>
  </article>;
}

/** The outside documents a step quotes: one disclosure away, each opening in a new tab. */
function StepSources({ sources }: { sources: readonly Source[] }) {
  const notice = useId();
  return <details className="course-details course-sources">
    <summary>{sources.length === 1 ? "Source" : `Sources (${sources.length})`}</summary>
    <span id={notice} className="visually-hidden">Opens in a new tab outside the lab.</span>
    <ul className="course-sources__list">
      {sources.map(source => <li key={source.url}>
        <a href={source.url} target="_blank" rel="noreferrer" aria-describedby={notice}>{source.publisher}, “{source.title}”</a>{" "}
        <span className="course-sources__read">read <time dateTime={source.read}>{readDate(source.read)}</time></span>
      </li>)}
    </ul>
  </details>;
}

const readDate = (iso: string) => new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
