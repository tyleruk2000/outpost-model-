/**
 * A lesson (`/courses/<course>/<lesson>?step=n`): one step per screen, with a strip of
 * step marks above it and Back and Next below; `?step=end` is the lesson's summary. The
 * step is in the address, so reload, the browser's Back and "continue" land on it.
 * Opening a lesson turns on the strip that follows the course on every screen.
 */
import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useRef } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { GlossedText } from "../../components/GlossedText";
import { Page } from "../../components/Page";
import { COMMON } from "../../content/courses/strings";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { COURSES, courseById } from "../../content/courses";
import { lessonsOf, type Course, type Lesson } from "../../content/courses/types";
import { followJourney } from "../start/journey";
import { progressQuery, stepKey, type CourseProgress } from "./api";
import { DamagedProgress } from "./CoursesScreen";
import { useCourseLab } from "./labData";
import { lessonDone, lessonHref, reviewSteps } from "./progress";
import { StepView } from "./StepView";
import "./courses.css";

/** The steps that make the person's tokeniser and model in this course, for "go to the step that makes one". */
export function makerHrefs(course: Course): Record<"tokeniser" | "run", string | undefined> {
  // This course's own step first; a course that makes none points to the earlier course's.
  const find = (name: string) => {
    for (const each of [course, ...COURSES.filter(other => other.id !== course.id)]) for (const { lesson } of lessonsOf(each)) {
      const index = lesson.steps.findIndex(step => step.exercise?.kind === "doit" && step.exercise.check.name === name);
      if (index >= 0) return lessonHref(each, lesson, index);
    }
    return undefined;
  };
  return { tokeniser: find("tokeniser_ready"), run: find("run_finished") };
}

function StepMarks({ course, lesson, current, progress }: { course: Course; lesson: Lesson; current: number | "end"; progress: CourseProgress | undefined }) {
  return <ol className="course-marks" aria-label="Steps of this lesson">
    {lesson.steps.map((step, index) => {
      const done = !!progress?.steps[stepKey(lesson.id, step.id)]?.done;
      const state = index === current ? "current" : done ? "done" : "todo";
      return <li key={step.id}>
        <Link to={lessonHref(course, lesson, index)} className="course-marks__mark" data-state={state} data-done={done ? "true" : undefined}
          aria-current={index === current ? "step" : undefined}
          aria-label={`Step ${index + 1} of ${lesson.steps.length}: ${step.title}${done ? ", done" : ""}`}>
          <span aria-hidden="true">{done ? "✓" : index + 1}</span>
        </Link>
      </li>;
    })}
  </ol>;
}

function LessonEnd({ course, lesson, progress }: { course: Course; lesson: Lesson; progress: CourseProgress | undefined }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => { heading.current?.focus(); }, [lesson.id]);
  const lessons = lessonsOf(course);
  const at = lessons.findIndex(entry => entry.lesson.id === lesson.id);
  const next = lessons[at + 1]?.lesson;
  const nextCourse = next ? undefined : COURSES[COURSES.findIndex(entry => entry.id === course.id) + 1];
  const done = lessonDone(lesson, progress);
  const open = lesson.steps.map((step, index) => ({ step, index })).filter(({ step }) => !progress?.steps[stepKey(lesson.id, step.id)]?.done);
  const toReview = reviewSteps(course, progress).filter(entry => entry.lesson.id === lesson.id).length;
  return <section className="course-end" aria-labelledby="lesson-end-title">
    <h2 id="lesson-end-title" ref={heading} tabIndex={-1}>{done === lesson.steps.length ? "Lesson finished" : "End of the lesson"}</h2>
    <p><span className="num">{done}</span> of <span className="num">{lesson.steps.length}</span> steps done.</p>
    {open.length > 0 && <>
      <p>Still to do:</p>
      <ul className="course-end__list">{open.map(({ step, index }) => <li key={step.id}><Link to={lessonHref(course, lesson, index)}>Step {index + 1}: {step.title}</Link></li>)}</ul>
    </>}
    {toReview > 0 && <p>{toReview === 1 ? "One answer" : `${toReview} answers`} from this lesson {toReview === 1 ? "is" : "are"} kept for <Link to={`/courses/${course.id}/review`}>review</Link>.</p>}
    {lesson.build && <>
      <h3>What you can now explain</h3>
      <ul className="course-end__list">{course.canExplain.map(line => <li key={line}>{line}</li>)}</ul>
    </>}
    <div className="course-end__actions">
      {next ? <Link className="button button--primary" to={lessonHref(course, next)}>Next lesson: {next.title}</Link>
        : nextCourse ? <>
          <Link className="button button--primary" to={lessonHref(nextCourse, lessonsOf(nextCourse)[0]!.lesson)}>Next course: {nextCourse.title}</Link>
          <Link to={`/courses/${course.id}`}>Back to the course</Link>
        </> : <Link className="button button--primary" to={`/courses/${course.id}`}>Back to the course</Link>}
      {next && <Link to={`/courses/${course.id}`}>All lessons of the course</Link>}
      {lesson.learningPath && <Link to={`/learn?lesson=${lesson.learningPath}`}>The same ideas in the Learning path</Link>}
    </div>
  </section>;
}

export function LessonScreen() {
  const { courseId, lessonId } = useParams();
  const [params] = useSearchParams();
  useLayoutEffect(() => followJourney(), []);
  const course = courseById(courseId);
  const found = course ? lessonsOf(course).find(entry => entry.lesson.id === lessonId) : undefined;
  const progress = useQuery({ ...progressQuery, enabled: !!found });
  const lab = useCourseLab(found?.lesson, course ? progress.data?.[course.id] : undefined);
  if (!course || !found) {
    return <Page title="Lesson not found">
      <Empty title="There is no such lesson" hint="The address may be mistyped, or the lesson may have moved." action={<Link to="/courses">Open Courses</Link>} />
    </Page>;
  }
  const { lesson, section } = found;
  const lessons = lessonsOf(course);
  const number = lessons.findIndex(entry => entry.lesson.id === lesson.id) + 1;
  const raw = params.get("step");
  const end = raw === "end";
  const index = end ? -1 : Math.min(lesson.steps.length - 1, Math.max(0, (Number.parseInt(raw ?? "1", 10) || 1) - 1));
  const record = progress.data?.[course.id];
  let body;
  if (progress.isPending) body = <Loading label="Reading your progress" />;
  else if (progress.isError) body = <ErrorState error={progress.error} retry={() => void progress.refetch()} />;
  else if (end) body = <LessonEnd course={course} lesson={lesson} progress={record} />;
  else {
    const step = lesson.steps[index]!;
    const last = index === lesson.steps.length - 1;
    body = <StepView key={`${lesson.id}/${step.id}`} course={course} lesson={lesson} step={step} progress={record} lab={lab}
      makeHref={makerHrefs(course)} position={`Step ${index + 1} of ${lesson.steps.length}`}
      next={<Link to={lessonHref(course, lesson, last ? "end" : index + 1)}>{last ? "Finish the lesson" : `Next step: ${lesson.steps[index + 1]!.title}`}</Link>}
      footer={<>
        {index > 0 ? <Link className="button" to={lessonHref(course, lesson, index - 1)}>Back</Link> : <Link className="button" to={`/courses/${course.id}`}>All lessons</Link>}
        <Link className="button button--primary" to={lessonHref(course, lesson, last ? "end" : index + 1)}>{last ? "Finish the lesson" : "Next"}</Link>
      </>} />;
  }
  return <Page title={lesson.title} lede={<><Link to={`/courses/${course.id}`}>{course.title}</Link> · <GlossedText text={section.title} terms={COMMON} /> · Lesson {number} of {lessons.length}</>}>
    <div className="course-lesson">
      <DamagedProgress progress={record} />
      <StepMarks course={course} lesson={lesson} current={end ? "end" : index} progress={record} />
      {body}
    </div>
  </Page>;
}
