/**
 * Review (`/courses/<course>/review?item=n`): the exercises answered wrong and not yet
 * answered right in review, one at a time, with the same feedback. The list is taken
 * when review opens, so answering one right does not move the others.
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { courseById } from "../../content/courses";
import { progressQuery } from "./api";
import { makerHrefs } from "./LessonScreen";
import { useCourseLab } from "./labData";
import { lessonHref, reviewSteps } from "./progress";
import { StepView } from "./StepView";
import "./courses.css";

export function ReviewScreen() {
  const { courseId } = useParams();
  const [params] = useSearchParams();
  const course = courseById(courseId);
  const progress = useQuery({ ...progressQuery, enabled: !!course });
  const [list, setList] = useState<{ lesson: string; step: string }[] | null>(null);
  // The lab as the answer's own lesson reads it (its tokeniser and run, when it names them).
  const shownAt = list && list.length > 0 ? list[Math.min(list.length - 1, Math.max(0, (Number.parseInt(params.get("item") ?? "1", 10) || 1) - 1))] : undefined;
  const lab = useCourseLab(course?.sections.flatMap(section => section.lessons).find(item => item.id === shownAt?.lesson), course ? progress.data?.[course.id] : undefined);
  if (!course) return <Page title="Course not found">
    <Empty title="There is no such course" hint="The address may be mistyped." action={<Link to="/courses">Open Courses</Link>} />
  </Page>;
  const record = progress.data?.[course.id];
  if (progress.isSuccess && list === null) setList(reviewSteps(course, record).map(({ lesson, step }) => ({ lesson: lesson.id, step: step.id })));
  let body;
  if (progress.isPending || (progress.isSuccess && list === null)) body = <Loading label="Reading your progress" />;
  else if (progress.isError) body = <ErrorState error={progress.error} retry={() => void progress.refetch()} />;
  else if (list!.length === 0) body = <Empty title="Nothing to review" hint="Every exercise you answered wrong has since been answered right in review, or you have not answered one wrong yet."
    action={<Link className="button" to={`/courses/${course.id}`}>Back to the course</Link>} />;
  else {
    const at = Math.min(list!.length - 1, Math.max(0, (Number.parseInt(params.get("item") ?? "1", 10) || 1) - 1));
    const entry = list![at]!;
    const lesson = course.sections.flatMap(section => section.lessons).find(item => item.id === entry.lesson)!;
    const step = lesson.steps.find(item => item.id === entry.step)!;
    const stepIndex = lesson.steps.indexOf(step);
    const href = (index: number) => `/courses/${course.id}/review${index === 0 ? "" : `?item=${index + 1}`}`;
    body = <StepView key={`${entry.lesson}/${entry.step}`} course={course} lesson={lesson} step={step} progress={record} lab={lab} review
      makeHref={makerHrefs(course)} position={`Review ${at + 1} of ${list!.length} · from “${lesson.title}”, step ${stepIndex + 1}`}
      next={at < list!.length - 1 ? <Link to={href(at + 1)}>Next answer to review</Link> : <Link to={`/courses/${course.id}`}>Finish review</Link>}
      footer={<>
        {at > 0 ? <Link className="button" to={href(at - 1)}>Back</Link> : <Link className="button" to={lessonHref(course, lesson, stepIndex)}>Open it in its lesson</Link>}
        {at < list!.length - 1 ? <Link className="button button--primary" to={href(at + 1)}>Next</Link>
          : <Link className="button button--primary" to={`/courses/${course.id}`}>Finish review</Link>}
      </>} />;
  }
  return <Page title="Review" lede={<>Answers you got wrong in <Link to={`/courses/${course.id}`}>{course.title}</Link>, asked again. Answer one right here and it leaves the review.</>}>
    <div className="course-lesson">{body}</div>
  </Page>;
}
