/**
 * A small strip at the top of every screen while the learner follows the first journey:
 * "Step n of 6: <step>. Next: <link>", and a button to hide it. It shows only after the
 * start screen was opened, and never takes focus.
 */
import { useLayoutEffect } from "react";
import { Link, useLocation } from "react-router";
import { hideJourney, journeySteps, noteVisit, useJourneyLab, useJourneyState, visitFor } from "./journey";
import "./start.css";

export function JourneyStrip() {
  const state = useJourneyState();
  const shown = state.active && !state.hidden;
  const { pathname } = useLocation();
  const { lab } = useJourneyLab(shown);
  useLayoutEffect(() => {
    if (!shown) return;
    const visit = visitFor(pathname);
    if (visit) noteVisit(visit);
  }, [pathname, shown]);
  // The start screen shows the whole journey itself; while the lists load, or if they
  // fail, the strip stays out of the way rather than guess.
  if (!shown || pathname === "/start" || !lab) return null;
  const steps = journeySteps(lab, state.visited);
  const next = steps.findIndex(step => !step.done);
  const done = steps.filter(step => step.done).length;
  return <nav className="journey-strip" aria-label="First steps">
    <ol className="journey-strip__dots" aria-hidden="true">
      {steps.map((step, index) => <li key={step.title} data-done={step.done ? "true" : "false"} data-next={index === next ? "true" : "false"} />)}
    </ol>
    {next < 0
      ? <p className="journey-strip__text">All six first steps done. <Link to="/learn">Carry on with the learning path</Link></p>
      : <p className="journey-strip__text">
        <span className="journey-strip__count">Step {next + 1} of {steps.length}:</span>{" "}
        <span className="visually-hidden">({done} done)</span>
        {steps[next]!.title}. <span className="journey-strip__next">Next:</span>{" "}
        {/* A new link for each step, so focus never sits on a link that now goes elsewhere. */}
        <Link key={steps[next]!.title} to={steps[next]!.href}>{steps[next]!.action}</Link>
        {" · "}<Link to="/start">All steps</Link>
      </p>}
    <button type="button" className="button button--small" data-no-explain="view" onClick={() => hideJourney()}>Hide steps</button>
  </nav>;
}
