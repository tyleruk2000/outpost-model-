/**
 * Courses (`/courses`): every course with its progress, a link to continue where the
 * person left off, and review when answers wait for it. A course (`/courses/<id>`): its
 * sections and lessons, each with its steps done.
 */
import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router";
import { GlossedText } from "../../components/GlossedText";
import { Page } from "../../components/Page";
import { COMMON } from "../../content/courses/strings";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { COURSES, courseById, FIRST_COURSE } from "../../content/courses";
import type { Course } from "../../content/courses/types";
import { progressQuery, type CourseProgress } from "./api";
import { continuePlace, courseCounts, lessonDone, lessonHref, reviewSteps } from "./progress";
import "./courses.css";

/** A course whose saved progress file could not be read: what happened and where to delete it. Its lessons still open. */
export function DamagedProgress({ progress }: { progress: CourseProgress | undefined }) {
  if (!progress?.damaged) return null;
  return <div className="course-damaged" role="status" aria-label="Saved progress could not be read">
    <p>{progress.damaged.message} Until it is deleted, this course shows no steps done and new answers are not saved.</p>
    <p><Link to="/storage">Delete it on Storage</Link>, under Other saved records, Course progress, to start the course afresh. Everything the lessons made in the lab stays.</p>
  </div>;
}

/** The one link that carries on: start, continue at a step, or (all done) open the course. */
export function ContinueLink({ course, progress, primary = true }: { course: Course; progress: CourseProgress | undefined; primary?: boolean }) {
  const place = continuePlace(course, progress);
  const started = !!progress?.updated_at;
  const className = primary ? "button button--primary" : "button";
  if (!place) return <Link className={className} to={`/courses/${course.id}`}>Open the course again</Link>;
  return <Link className={className} to={lessonHref(course, place.lesson, place.step)}>
    {started ? `Continue: ${place.lesson.title}, step ${place.step + 1}` : `Start: ${place.lesson.title}`}
  </Link>;
}

/** `named`: in the list of every course, where each card has one, the link's name says which course. */
function ReviewLink({ course, progress, named = false }: { course: Course; progress: CourseProgress | undefined; named?: boolean }) {
  const count = reviewSteps(course, progress).length;
  if (count === 0) return null;
  return <Link to={`/courses/${course.id}/review`}>Review {count === 1 ? "one answer" : `${count} answers`} you got wrong
    {named && <span className="visually-hidden"> in {course.title}</span>}</Link>;
}

export function CoursesScreen() {
  const progress = useQuery(progressQuery);
  const lede = "Short lessons on the lab's real screens: one idea per step, an exercise with feedback on most, and a build at the end of each course. No scores, only progress.";
  let body;
  if (progress.isPending) body = <Loading label="Reading your progress" />;
  else if (progress.isError) body = <ErrorState error={progress.error} retry={() => void progress.refetch()} />;
  else {
    const started = COURSES.some(course => progress.data[course.id]?.updated_at);
    body = <>
      {!started && <Empty title="No course started yet" hint={<GlossedText text={`If you are new to all this, start with “${FIRST_COURSE.title}”. It needs nothing installed; you make everything as you go.`} terms={COMMON} />}
        action={<ContinueLink course={FIRST_COURSE} progress={undefined} />} />}
      <ol className="course-list">
        {COURSES.map((course, index) => {
          const record = progress.data[course.id];
          const counts = courseCounts(course, record);
          return <li key={course.id} className="course-card">
            <p className="course-card__number">Course {index + 1} of {COURSES.length}</p>
            <h2><Link to={`/courses/${course.id}`}>{course.title}</Link></h2>
            <p><GlossedText text={course.summary} terms={COMMON} /></p>
            <p className="course-card__progress"><span className="num">{counts.lessonsFinished}</span> of <span className="num">{counts.lessons}</span> lessons finished
              {" · "}<span className="num">{counts.stepsDone}</span> of <span className="num">{counts.steps}</span> steps done</p>
            <progress className="course-card__bar" max={counts.steps} value={counts.stepsDone} aria-label={`${course.title}: steps done`} />
            <DamagedProgress progress={record} />
            <div className="course-card__actions">
              {(started || index > 0) && <ContinueLink course={course} progress={record} primary={false} />}
              <ReviewLink course={course} progress={record} named />
            </div>
          </li>;
        })}
      </ol>
      <p className="course-note">Your progress is kept by the lab, in its data folder, so it follows you to another browser on the lab. Storage lists it under Other saved records, where each course's progress can be deleted.</p>
    </>;
  }
  return <Page title="Courses" lede={lede}>{body}</Page>;
}

export function CourseScreen() {
  const { courseId } = useParams();
  const course = courseById(courseId);
  const progress = useQuery({ ...progressQuery, enabled: !!course });
  if (!course) return <Page title="Course not found">
    <Empty title="There is no such course" hint="The address may be mistyped." action={<Link to="/courses">Open Courses</Link>} />
  </Page>;
  let body;
  if (progress.isPending) body = <Loading label="Reading your progress" />;
  else if (progress.isError) body = <ErrorState error={progress.error} retry={() => void progress.refetch()} />;
  else {
    const record = progress.data[course.id];
    const place = continuePlace(course, record);
    let number = 0;
    body = <>
      <DamagedProgress progress={record} />
      <div className="course-card__actions">
        <ContinueLink course={course} progress={record} />
        <ReviewLink course={course} progress={record} />
      </div>
      {course.sections.map(section => <section key={section.id} className="course-section" aria-labelledby={`section-${section.id}`}>
        <h2 id={`section-${section.id}`}>{section.title}</h2>
        <ol className="course-lessons">
          {section.lessons.map(lesson => {
            number += 1;
            const done = lessonDone(lesson, record);
            const state = done === lesson.steps.length ? "Done" : place?.lesson.id === lesson.id ? "Next" : done > 0 ? "Started" : "Later";
            return <li key={lesson.id} className="course-lesson-row" data-state={state.toLowerCase()}>
              <span className="course-lesson-row__number" aria-hidden="true">{number}</span>
              <span className="course-lesson-row__body">
                <Link to={lessonHref(course, lesson)}>{lesson.title}</Link>{" "}
                <span className="course-lesson-row__state">{state}</span>
                <span className="course-lesson-row__line"><GlossedText text={lesson.summary} terms={COMMON} /></span>
                <span className="course-lesson-row__line"><span className="num">{done}</span> of <span className="num">{lesson.steps.length}</span> steps done · about {lesson.minutes} minutes{lesson.makes ? ` · makes ${lesson.makes}` : ""}</span>
              </span>
            </li>;
          })}
        </ol>
      </section>)}
    </>;
  }
  return <Page title={course.title} lede={<><GlossedText text={course.summary} terms={COMMON} /> <Link to="/courses">All courses</Link></>}>{body}</Page>;
}
