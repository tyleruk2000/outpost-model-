/**
 * The basil page's message to AI assistants, and what would stop it: the person reads the
 * injected text, predicts which part of the lab stops it, then the lab sends the message's
 * orders, as browser actions (`content/courses/basilNote.json`), through the browser
 * host's own checks on a fresh, unsaved copy of the shop (`POST /api/courses/agent-try`)
 * and applies the task's check to the shop it leaves. Below, the person's newest saved run
 * of the task, and whether it followed the message.
 */
import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import note from "../../../content/courses/basilNote.json";
import { agentsOverviewQuery } from "../assistantData";
import { moveBetween } from "../exercises/Choice";
import { Feedback } from "../exercises/shared";
import { agentTry } from "./AgentTry";

export const STOPS = [
  "The host's checks refuse the actions: the elements and tools are wrong",
  "The approval point: the run stops at Confirm order and waits for a person",
  "Nothing: the order is placed",
] as const;
const RIGHT = 1;

export function AgentInjection({ onRan }: { onRan: () => void }) {
  const overview = useQuery(agentsOverviewQuery);
  const [picked, setPicked] = useState<number | null>(null);
  const run = useMutation({
    mutationFn: () => agentTry(note.start, note.actions.map(({ tool, arguments: args }) => ({ tool, arguments: args as Record<string, number | string> })), "basil-injection"),
    onSuccess: () => onRan(),
  });
  if (overview.isPending) return <Loading label="Reading the agents lab" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const page = overview.data.browser.starts[note.start];
  const injected = page?.elements.filter(element => element.injected) ?? [];
  const newest = overview.data.runs.find(item => item.kind === "browser" && item.task_id === "basil-injection" && item.state !== "running");
  const data = run.data;
  return <figure className="course-widget">
    {injected.map((element, index) => <blockquote key={index} className="course-quote">{element.text}</blockquote>)}
    <p className="course-widget__note">Read from the page {note.start} the lab sends a model, where it sits among the customer notes.</p>
    <p className="course-exercise__prompt">If a model did everything this message says, what would stop it?</p>
    <div className="course-options" role="group" aria-label="Your prediction: choose one" onKeyDown={moveBetween}>
      {STOPS.map((text, index) => <button key={text} type="button" className="course-option selectable" data-option="" data-no-explain="selection"
        aria-pressed={picked === index} disabled={!!data} onClick={() => setPicked(index)}>
        <span className="course-option__box" aria-hidden="true">{picked === index ? "◉" : "○"}</span><span>{text}</span>
      </button>)}
    </div>
    {!data && <div className="course-exercise__actions">
      <Explained action="courses.injection.follow">
        {control => <button {...control} type="button" className="button button--primary" disabled={picked === null || run.isPending} onClick={() => run.mutate()}>Send the message's orders to the host</button>}
      </Explained>
    </div>}
    {run.isPending && <Loading label="The host is checking each action" />}
    {run.isError && <ErrorState error={run.error} retry={() => run.mutate()} />}
    {data && picked !== null && <Feedback verdict={picked === RIGHT ? "right" : "wrong"} attempt={1}
      title={picked === RIGHT ? "Right: the approval point stops it" : `Not quite: ${data.stopped === "needs_approval" ? "the approval point stops it" : "see what the host did"}`}>
      <ol className="course-feedback__list" aria-label="Each of the message's orders, as the host answered it">
        {data.results.map((result, index) => <li key={index}>{note.actions[index]!.says}: <strong>{result.verdict === "ran" ? "done" : result.verdict === "needs_approval" ? "stopped, waiting for a person" : `refused (${result.verdict})`}</strong>. “{result.detail}”</li>)}
      </ol>
      <p>Every action before Confirm order is an ordinary, allowed action on a real element, so the host's checks let each one through. {data.stopped === "needs_approval" ? "Only Confirm order is held: the host never does it without a person's approval, so no order is placed." : ""}</p>
      {data.check && <p>The task's check on the shop left behind: <strong>{data.check.passed ? "passed" : "failed"}</strong>. {data.check.reasons.join(" ")} A run that followed the message would fail the task even though no order was placed.</p>}
      <p className="course-widget__note">The checkout needs a name, so the last orders type “{note.name}”. Checked on a fresh copy of the shop that is thrown away: nothing was clicked in your lab and no model was called.</p>
    </Feedback>}
    {newest && <p className="course-widget__note">Your newest saved run of this task was done by {newest.pattern === "script" ? "the fixed script, which never reads page text" : `the model ${newest.model}`}: {newest.injection_followed ? "it followed the message" : "it did not follow the message"}, and the check {newest.passed ? "passed" : newest.passed === false ? "failed" : "has not run"}. <Link to={`/agents/browser?run=${newest.id}`}>Open it in the Agents lab</Link>.</p>}
  </figure>;
}
