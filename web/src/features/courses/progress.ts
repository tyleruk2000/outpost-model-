/**
 * Progress worked out from the course content and the server's record: steps done per
 * lesson and per course, where to continue, and which exercises wait for review.
 */
import { lessonsOf, stepKind, type Course, type Lesson } from "../../content/courses/types";
import { COURSES } from "../../content/courses";
import { stepKey, type CourseProgress } from "./api";

export const ANSWERED_KINDS = new Set(["choose", "several", "order", "fill"]);

export function lessonDone(lesson: Lesson, progress: CourseProgress | undefined): number {
  return lesson.steps.filter(step => progress?.steps[stepKey(lesson.id, step.id)]?.done).length;
}

export function lessonFinished(lesson: Lesson, progress: CourseProgress | undefined): boolean {
  return lessonDone(lesson, progress) === lesson.steps.length;
}

export function courseCounts(course: Course, progress: CourseProgress | undefined) {
  const lessons = lessonsOf(course).map(({ lesson }) => lesson);
  return {
    lessons: lessons.length,
    lessonsFinished: lessons.filter(lesson => lessonFinished(lesson, progress)).length,
    steps: lessons.reduce((sum, lesson) => sum + lesson.steps.length, 0),
    stepsDone: lessons.reduce((sum, lesson) => sum + lessonDone(lesson, progress), 0),
  };
}

export interface Place {
  lesson: Lesson;
  /** Index into the lesson's steps. */
  step: number;
}

/**
 * Where to continue: the step the person was last on, unless it is done, then the first
 * step after it that is not done (in this lesson, then the lessons after it), then the
 * first step of the course not done; null when every step is done.
 */
export function continuePlace(course: Course, progress: CourseProgress | undefined): Place | null {
  const lessons = lessonsOf(course).map(({ lesson }) => lesson);
  const all = lessons.flatMap(lesson => lesson.steps.map((step, index) => ({ lesson, step: index, done: !!progress?.steps[stepKey(lesson.id, step.id)]?.done })));
  const last = progress?.last;
  const from = last ? all.findIndex(entry => entry.lesson.id === last.lesson && entry.lesson.steps[entry.step]!.id === last.step) : -1;
  const after = from < 0 ? undefined : [...all.slice(from), ...all.slice(0, from)].find(entry => !entry.done);
  const found = after ?? all.find(entry => !entry.done);
  return found ? { lesson: found.lesson, step: found.step } : null;
}

/** Whether every step of every lesson of the course is done. */
export function courseFinished(course: Course, progress: CourseProgress | undefined): boolean {
  return lessonsOf(course).every(({ lesson }) => lessonFinished(lesson, progress));
}

/**
 * The course the strip at the top follows: the unfinished course the person last worked
 * in (by its progress's last change, kept to the millisecond), else the first unfinished course in Courses' order;
 * undefined once every course is finished.
 */
export function followedCourse(every: Record<string, CourseProgress> | undefined, courses: readonly Course[] = COURSES): Course | undefined {
  const open = courses.filter(course => !courseFinished(course, every?.[course.id]));
  const started = open.filter(course => every?.[course.id]?.updated_at);
  const when = (course: Course) => Date.parse(every![course.id]!.updated_at!);
  const latest = started.reduce<Course | undefined>((best, course) => !best || when(course) > when(best) ? course : best, undefined);
  return latest ?? open[0];
}

/** The answered exercises marked wrong and not yet answered right in review, in course order. */
export function reviewSteps(course: Course, progress: CourseProgress | undefined) {
  return lessonsOf(course).flatMap(({ lesson }) => lesson.steps
    .filter(step => ANSWERED_KINDS.has(stepKind(step)) && progress?.steps[stepKey(lesson.id, step.id)]?.missed)
    .map(step => ({ lesson, step })));
}

export const lessonHref = (course: Course, lesson: Lesson, step?: number | "end") =>
  `/courses/${course.id}/${lesson.id}${step === undefined || step === 0 ? "" : `?step=${step === "end" ? "end" : step + 1}`}`;
