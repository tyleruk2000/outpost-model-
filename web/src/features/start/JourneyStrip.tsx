/**
 * A small strip at the top of every screen while the learner follows a course:
 * "<course>, lesson n of N: <lesson>. Next: <continue>", one mark per lesson and a button
 * to hide it. It follows the unfinished course the person last worked in, else the first
 * unfinished one (`followedCourse`). It shows only after the start screen or a lesson was
 * opened, never on the start screen or a course screen (which show the same), and never
 * takes focus. The six first things to make are steps of the course's lessons, so the
 * strip and the start screen name one path.
 */
import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect } from "react";
import { Link, useLocation } from "react-router";
import { COURSES } from "../../content/courses";
import { lessonsOf } from "../../content/courses/types";
import { progressQuery } from "../courses/api";
import { continuePlace, followedCourse, lessonFinished, lessonHref } from "../courses/progress";
import { hideJourney, noteVisit, useJourneyState, visitFor } from "./journey";
import "./start.css";

export function JourneyStrip() {
  const state = useJourneyState();
  const shown = state.active && !state.hidden;
  const { pathname } = useLocation();
  const progress = useQuery({ ...progressQuery, enabled: shown });
  useLayoutEffect(() => {
    if (!shown) return;
    const visit = visitFor(pathname);
    if (visit) noteVisit(visit);
  }, [pathname, shown]);
  // The start screen and the course's own screens show the whole course themselves;
  // while progress loads, or if it fails, the strip stays out of the way rather than guess.
  if (!shown || pathname === "/start" || pathname.startsWith("/courses") || !progress.data) return null;
  const course = followedCourse(progress.data);
  const hide = <button type="button" className="button button--small" data-no-explain="view" onClick={() => hideJourney()}>Hide steps</button>;
  if (!course) return <nav className="journey-strip" aria-label="Guided course">
    <p className="journey-strip__text">Every course finished. <Link to="/courses">Open Courses</Link> to review your answers.</p>
    {hide}
  </nav>;
  const record = progress.data[course.id];
  const lessons = lessonsOf(course).map(({ lesson }) => lesson);
  const place = continuePlace(course, record);
  const at = place ? lessons.indexOf(place.lesson) : -1;
  const done = lessons.filter(lesson => lessonFinished(lesson, record)).length;
  return <nav className="journey-strip" aria-label="Guided course">
    <ol className="journey-strip__dots" aria-hidden="true">
      {lessons.map((lesson, index) => <li key={lesson.id} data-done={lessonFinished(lesson, record) ? "true" : "false"} data-next={index === at ? "true" : "false"} />)}
    </ol>
    {place && <p className="journey-strip__text">
        <span className="journey-strip__count">{course.title}, lesson {at + 1} of {lessons.length}:</span>{" "}
        <span className="visually-hidden">({done} finished)</span>
        {place.lesson.title}. <span className="journey-strip__next">Next:</span>{" "}
        {/* A new link for each place, so focus never sits on a link that now goes elsewhere. */}
        <Link key={`${place.lesson.id}/${place.step}`} to={lessonHref(course, place.lesson, place.step)}>
          {record?.updated_at ? `Back to the lesson, step ${place.step + 1}` : "Start the first lesson"}</Link>
        {" · "}<Link to={course === COURSES[0] ? "/start" : `/courses/${course.id}`}>All lessons</Link>
      </p>}
    {hide}
  </nav>;
}
