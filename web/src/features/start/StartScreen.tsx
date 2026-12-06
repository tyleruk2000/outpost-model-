/**
 * The front door (`/start`, and `/` while the lab is empty): one path from nothing to
 * chatting with a model you trained, with one action at a time. Opening it turns on the
 * strip that follows the learner through the same six steps on every screen.
 */
import { useLayoutEffect } from "react";
import { Link, Navigate } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { GlossedText } from "../../components/GlossedText";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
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

export function StartScreen() {
  useLayoutEffect(() => followJourney(), []);
  const state = useJourneyState();
  const { lab, pending, error, retry } = useJourneyLab(true);
  let body;
  if (error) body = <ErrorState error={error} retry={retry} />;
  else if (pending || !lab) body = <Loading label="Reading what the lab holds" />;
  else {
    const steps = journeySteps(lab, state.visited);
    const next = steps.findIndex(step => !step.done);
    const nothingYet = next === 0;
    body = <>
      <section className="start-next" aria-labelledby="start-next-title">
        {next < 0 ? <>
          <h2 id="start-next-title">All six first steps done</h2>
          <p>You have made a model from your own dataset and looked inside it. The learning path explains each idea in turn, with pictures and exercises.</p>
          <Link className="button button--primary" to="/learn">Carry on with the learning path</Link>
        </> : <>
          <h2 id="start-next-title">{nothingYet ? "Your first step" : `Step ${next + 1} of ${steps.length}: ${steps[next]!.title.toLowerCase()}`}</h2>
          <p><GlossedText text={steps[next]!.what} terms={TERMS} /></p>
          <Link className="button button--primary start-next__action" to={steps[next]!.href}>
            {nothingYet ? "Start here" : steps[next]!.action}
          </Link>
          {nothingYet && <p className="start-next__note">Start here opens Datasets with the built-in sample chosen. Nothing is made until you press Make dataset there, and nothing is downloaded.</p>}
        </>}
      </section>
      <LearningFlow label="From text to a model you can chat with" steps={pictures} />
      <section aria-labelledby="start-steps-title">
        <h2 id="start-steps-title" className="start-steps__title">The six first steps</h2>
        <ol className="start-steps">
          {steps.map((step, index) => <li key={step.title} className="start-step" data-state={step.done ? "done" : index === next ? "next" : "later"}>
            <span className="start-step__number" aria-hidden="true">{index + 1}</span>
            <span className="start-step__body">
              <strong><GlossedText text={step.title} terms={TERMS} /></strong>{" "}
              <span className="start-step__state">{step.done ? "Done" : index === next ? "Next" : "Later"}</span>
              <span className="start-step__what"><GlossedText text={step.what} terms={TERMS} /></span>
              {step.done && <Link to={step.href}>Open it again</Link>}
            </span>
          </li>)}
        </ol>
        <p className="start-steps__note">A strip at the top of each screen shows the step you are on and the next action. You can hide it there; opening this screen shows it again.</p>
      </section>
    </>;
  }
  return <Page title="Start here" lede={<>Make a small <GlossaryTerm term="Language model">language model</GlossaryTerm> from text on this computer, then look inside it. Six steps, one action at a time; nothing is downloaded.</>}>
    {body}
    <p className="start-other">Other ways in: <Link to="/tiny-laboratory">Tiny laboratory</Link>, a complete built-in experiment with no dataset to prepare · <Link to="/learn">Learning path</Link>, the ideas in order, from no assumed knowledge.</p>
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
