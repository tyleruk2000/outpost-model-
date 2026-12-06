/**
 * The front door (`/start`, and `/` while the lab is empty): one path from nothing to a
 * model you trained, the guided course "How a language model writes", with one action at
 * a time. Its one primary button takes the course (or continues it). The six first things
 * to make (dataset, tokeniser, first training, the run, Explore, Chat) are steps of the
 * course's lessons, listed under the lesson that makes them. Opening it turns on the strip
 * that follows the course on every screen.
 */
import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect } from "react";
import { Link, Navigate } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { GlossedText } from "../../components/GlossedText";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { FIRST_COURSE } from "../../content/courses";
import { lessonsOf } from "../../content/courses/types";
import { COMMON } from "../../content/courses/strings";
import { progressQuery } from "../courses/api";
import { ContinueLink } from "../courses/CoursesScreen";
import { continuePlace, lessonDone, lessonHref } from "../courses/progress";
import { followJourney, journeySteps, useJourneyLab, useJourneyState } from "./journey";
import "./start.css";

/** The words the steps use, each linked to its glossary entry where it first appears. */
const TERMS = [["dataset", "Dataset"], ["tokeniser", "Tokeniser"], ["tokens", "Token"], ["CPU", "CPU"], ["loss", "Loss"]] as const;

const pictures: FlowStep[] = [
  { visual: "text", label: "Dataset", detail: "Text to learn from", why: "" },
  { visual: "pieces", label: "Tokeniser", detail: "Text cut into numbered pieces", why: "" },
  { visual: "adjust", label: "Train", detail: "Practise predicting the next piece", why: "" },
  { visual: "record", label: "Run", detail: "Watch the errors fall", why: "" },
  { visual: "inspect", label: "Explore", detail: "Look inside the trained model", why: "" },
  { visual: "chat", label: "Chat", detail: "Read what it writes", why: "" },
];

/** Which of the course's lessons makes each of the six first things (by `journeySteps` index). */
export const MADE_IN: Record<number, string> = {
  0: "text-to-tokens", 1: "text-to-tokens", 2: "tokens-to-numbers", 3: "next-token", 4: "next-token", 5: "build-continue",
};

export function StartScreen() {
  useLayoutEffect(() => followJourney(), []);
  const state = useJourneyState();
  const { lab, pending, error, retry } = useJourneyLab(true);
  const progress = useQuery(progressQuery);
  const course = FIRST_COURSE;
  let body;
  if (error || progress.isError) body = <ErrorState error={error ?? progress.error} retry={() => { retry(); if (progress.isError) void progress.refetch(); }} />;
  else if (pending || !lab || progress.isPending) body = <Loading label="Reading what the lab holds" />;
  else {
    const record = progress.data[course.id];
    const steps = journeySteps(lab, state.visited);
    const place = continuePlace(course, record);
    const started = !!record?.updated_at;
    const lessons = lessonsOf(course).map(({ lesson }) => lesson);
    body = <>
      <section className="start-next" aria-labelledby="start-next-title">
        {!place ? <>
          <h2 id="start-next-title">Guided course finished</h2>
          <p>You have made a model from your own dataset and watched it write. The next courses show how it learns and how a model becomes an assistant.</p>
          <Link className="button button--primary" to="/courses">Choose the next course</Link>
        </> : <>
          <h2 id="start-next-title">{started ? "Carry on with the guided course" : "Your first step"}</h2>
          <p><GlossedText text={`The guided course, “${course.title}”, takes you from text to a model of your own in ${lessons.length} short lessons, with an exercise on most steps. You make each thing in the lab as you go, on this computer's CPU; nothing is downloaded.`} terms={TERMS} /></p>
          {started ? <ContinueLink course={course} progress={record} />
            : <Link className="button button--primary start-next__action" to={lessonHref(course, lessons[0]!)}>Take the guided course</Link>}
          {!started && <p className="start-next__note">It opens the first lesson. Nothing is made until a step asks you to make it.</p>}
        </>}
      </section>
      <LearningFlow label="From text to a model you can chat with" steps={pictures} />
      <section aria-labelledby="start-steps-title">
        <h2 id="start-steps-title" className="start-steps__title">The guided course, lesson by lesson</h2>
        <ol className="start-steps">
          {lessons.map((lesson, index) => {
            const done = lessonDone(lesson, record);
            const mark = done === lesson.steps.length ? "done" : place?.lesson.id === lesson.id ? "next" : "later";
            const made = steps.filter((_, at) => MADE_IN[at] === lesson.id);
            return <li key={lesson.id} className="start-step" data-state={mark}>
              <span className="start-step__number" aria-hidden="true">{index + 1}</span>
              <span className="start-step__body">
                <strong><Link to={lessonHref(course, lesson)}>{lesson.title}</Link></strong>{" "}
                <span className="start-step__state">{mark === "done" ? "Done" : mark === "next" ? "Next" : "Later"}</span>
                <span className="start-step__what"><GlossedText text={lesson.summary} terms={COMMON} /> {done} of {lesson.steps.length} steps done.</span>
                {made.length > 0 && <span className="start-step__what">In the lab: {made.map((step, at) => <span key={step.title}>{at > 0 ? "; " : ""}
                  <GlossedText text={step.title.toLowerCase()} terms={TERMS} /> ({step.done ? <Link to={step.href}>done, open it</Link> : "not yet"})</span>)}.</span>}
              </span>
            </li>;
          })}
        </ol>
        <p className="start-steps__note">A strip at the top of each screen shows the lesson you are on and links back to it. You can hide it there; opening this screen shows it again.</p>
      </section>
    </>;
  }
  return <Page title="Start here" lede={<>Make a small <GlossaryTerm term="Language model">language model</GlossaryTerm> from text on this computer, then watch it write. One guided course, one action at a time; nothing is downloaded.</>}>
    {body}
    <p className="start-other">Other ways in: <Link to="/courses">All courses</Link>, three courses from how a model writes to how it becomes an assistant · <Link to="/tiny-laboratory">Tiny laboratory</Link>, a complete built-in experiment with no dataset to prepare · <Link to="/learn">Learning path</Link>, the ideas in order, to read at your own pace.</p>
  </Page>;
}

/** `/`: the start screen while the lab holds no dataset and no run; otherwise Datasets, as before. */
export function FrontDoor() {
  const { lab, error } = useJourneyLab(true);
  if (error) return <Navigate to="/datasets" replace />;
  if (!lab) return <Loading label="Opening the lab" />;
  const empty = lab.datasets.length === 0 && lab.runs.length === 0;
  return <Navigate to={empty ? "/start" : "/datasets"} replace />;
}
