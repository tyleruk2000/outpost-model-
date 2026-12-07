/**
 * The agent loop, stepped through on the person's own saved browser run
 * (`POST /api/courses/agent-loop`, read only): for each action, the page the run saw
 * (observation), what it did (action) and what came back (result). At the first
 * `predictions` actions on a numbered element, the person picks the element they expect
 * from the real page before the run's choice is shown. Below, the size of each request
 * the lab's agent loop sends for these actions, with every page and with only the latest
 * page, rebuilt by the lab's own code; and, when a model has run the task, the prompt
 * tokens Ollama reported for each of that run's calls.
 */
import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../../api/client";
import { Explained } from "../../../components/ControlHelp";
import { LineChart } from "../../../components/LineChart";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { formatCount } from "../../../components/format";
import { PageMock } from "../../agents/BrowserTab";
import type { PageView, RunSummary } from "../../agents/api";
import "../../agents/agents.css";
import { agentsOverviewQuery } from "../assistantData";
import { moveBetween } from "../exercises/Choice";
import { Feedback } from "../exercises/shared";

export interface LoopStep { index: number | null; call: number | null; tool: string; arguments: Record<string, unknown>; verdict: string; detail: string; from: string; to: string; page: PageView }
export interface AgentLoopData {
  run_id: string; pattern: "script" | "agent"; created_at: string; state: string; ended_detail: string | null; model: string;
  task: { id: string; title: string; goal: string }; check: { passed: boolean; reasons: string[]; rule: string } | null;
  steps: LoopStep[]; sizes: { every_page: number[]; latest_page: number[] }; calls: { n: number; prompt_tokens: number | null }[]; keep: "all" | "last" | null;
}

export const agentLoopQuery = (runId: string) => ({
  queryKey: ["courses", "agent-loop", runId] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.post<AgentLoopData>("/api/courses/agent-loop", { run_id: runId }, { signal }),
});

/** The element number an action names, when it names one the page has. */
export function namedElement(step: LoopStep): number | null {
  const raw = step.arguments.element;
  const number = typeof raw === "number" ? raw : typeof raw === "string" && /^\d+$/.test(raw.trim()) ? Number(raw) : null;
  return number !== null && step.page.elements.some(element => element.number === number) ? number : null;
}

const VERDICT_WORDS: Record<string, string> = { ran: "Done", needs_approval: "Stopped: waits for a person", refused: "Refused", bad_arguments: "Refused", unknown_tool: "Refused", tool_error: "The shop refused it" };

function actionWords(step: LoopStep): string {
  const number = namedElement(step);
  const element = number === null ? undefined : step.page.elements.find(item => item.number === number);
  const text = typeof step.arguments.text === "string" ? ` with the text “${step.arguments.text}”` : "";
  return `${step.tool}${number !== null ? ` [${number}]` : ""}${element ? ` (${element.kind} “${element.text}”)` : ""}${text}`;
}

export function AgentLoop({ task, predictions, onRan }: { task: string; predictions: number; onRan: () => void }) {
  const overview = useQuery(agentsOverviewQuery);
  if (overview.isPending) return <Loading label="Reading the agents lab" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const title = overview.data.browser.tasks.find(item => item.id === task)?.title ?? task;
  const runs = overview.data.runs.filter(item => item.kind === "browser" && item.task_id === task && item.state !== "running");
  const script = runs.find(item => item.pattern === "script");
  const model = runs.find(item => item.pattern === "agent");
  if (!script) return <Empty title={`No fixed-script run of “${title}” yet`} hint="This step reads your newest run of it. Run it in the Browser agent tab (the step before this one says how), then come back."
    action={<Link className="button" to={`/agents/browser?task=${task}`}>Open the Browser agent tab</Link>} />;
  return <div className="course-widget course-loop">
    <Stepper run={script} predictions={predictions} onRan={onRan} />
    {model && <ModelCalls run={model} />}
  </div>;
}

function Stepper({ run, predictions, onRan }: { run: RunSummary; predictions: number; onRan: () => void }) {
  const loop = useQuery(agentLoopQuery(run.id));
  const [at, setAt] = useState(0);
  const [picked, setPicked] = useState<number | null>(null);
  const [revealed, setRevealed] = useState(false);
  const steps = loop.data?.steps.length ?? 0;
  const asked = loop.data ? loop.data.steps.map((step, index) => ({ step, index })).filter(({ step }) => namedElement(step) !== null).slice(0, predictions).map(({ index }) => index) : [];
  // The step is done once the person has seen the run's last action.
  const finished = steps > 0 && at === steps - 1 && (revealed || !asked.includes(at));
  const told = useRef(false);
  useEffect(() => { if (finished && !told.current) { told.current = true; onRan(); } }, [finished, onRan]);
  // "Next action" goes away when pressed: the new action's heading takes focus, so the keyboard carries on from there.
  const heading = useRef<HTMLHeadingElement>(null);
  const moved = useRef(false);
  useEffect(() => { if (moved.current) heading.current?.focus(); }, [at]);
  if (loop.isPending) return <Loading label="Reading your run step by step" />;
  if (loop.isError) return <ErrorState error={loop.error} retry={() => void loop.refetch()} />;
  const data = loop.data;
  if (!data.steps.length) return <Empty title="This run did no action" hint="Run the task again in the Browser agent tab, then come back." />;
  const step = data.steps[at]!;
  const predicting = asked.includes(at);
  const shown = revealed || !predicting;
  const last = at === data.steps.length - 1;
  const options = step.page.elements.filter(element => element.number !== undefined);
  const next = () => { moved.current = true; setAt(at + 1); setPicked(null); setRevealed(false); };
  return <>
    <p className="course-widget__note">Your newest fixed-script run of “{data.task.title}” ({new Date(data.created_at).toLocaleString("en-GB")}): {data.steps.length === 1 ? "one action" : `${data.steps.length} actions`}. Task: {data.task.goal}</p>
    <section className="course-loop__step" aria-labelledby="course-loop-step">
      <h3 id="course-loop-step" className="course-loop__heading" ref={heading} tabIndex={-1}>Action {at + 1} of {data.steps.length}</h3>
      <p className="course-loop__label">1. Observation: the page as the loop sends it</p>
      <PageMock page={step.page} target={shown ? namedElement(step) : null} caption={`The page ${step.page.address} before action ${at + 1}, drawn from the text sent.`} />
      <details className="course-details">
        <summary>The exact text of this page</summary>
        <pre className="course-pre">{step.page.observation}</pre>
      </details>
      {predicting && <>
        <p className="course-exercise__prompt">2. Action: which element do you expect the run to act on next?</p>
        <div className="course-options" role="group" aria-label="Elements on this page: choose the one you expect" onKeyDown={moveBetween}>
          {options.map(element => <button key={element.number} type="button" className="course-option" data-option="" data-no-explain="selection" disabled={revealed}
            aria-pressed={picked === element.number} onClick={() => setPicked(element.number!)}>
            <span className="course-option__box" aria-hidden="true">{picked === element.number ? "◉" : "○"}</span>
            <span>[{element.number}] {element.kind} “{element.text}”</span>
          </button>)}
        </div>
        {!revealed && <div className="course-exercise__actions">
          <Explained action="courses.loop.reveal">
            {control => <button {...control} type="button" className="button" disabled={picked === null} onClick={() => setRevealed(true)}>Show what the run did</button>}
          </Explained>
        </div>}
      </>}
      {shown && <Revealed step={step} picked={predicting ? picked : null} at={at} />}
      {shown && !last && <div className="course-exercise__actions">
        <Explained action="courses.loop.next">
          {control => <button {...control} type="button" className="button button--primary" onClick={next}>Next action</button>}
        </Explained>
      </div>}
      {shown && last && <p role="status">That was the run's last action. {data.ended_detail ?? ""} {data.check ? `The check on the shop: ${data.check.passed ? "passed" : `failed (${data.check.reasons.join(" ")})`}.` : ""}</p>}
    </section>
    <Growth data={data} />
  </>;
}

function Revealed({ step, picked, at }: { step: LoopStep; picked: number | null; at: number }) {
  const body = <>
    <p><strong>{picked === null ? "2. Action: " : ""}</strong>{actionWords(step)}{step.index === null ? "" : `, by the ${step.call === null ? "script" : "model"}`}.</p>
    <p><strong>3. Result: </strong>{VERDICT_WORDS[step.verdict] ?? step.verdict}. The host's words: “{step.detail}”{step.verdict === "ran" && step.to !== step.from ? ` The next observation is ${step.to}.` : ""}</p>
  </>;
  if (picked === null) return <div className="course-loop__reveal">{body}</div>;
  const right = picked === namedElement(step);
  return <Feedback verdict={right ? "right" : "wrong"} attempt={at + 1} title={right ? `Right: the run acted on [${picked}]` : `The run acted on [${namedElement(step)}], not [${picked}]`}>{body}</Feedback>;
}

/** What each request of the loop carries for these actions, both ways the lab can send pages. */
function Growth({ data }: { data: AgentLoopData }) {
  const { every_page: every, latest_page: latest } = data.sizes;
  const series = [
    { name: "Every page sent", points: every.map((y, i) => ({ x: i + 1, y })), dots: true },
    { name: "Only the latest page", points: latest.map((y, i) => ({ x: i + 1, y })), dots: true, dash: "6 3" },
  ];
  const end = every.length - 1;
  return <figure className="course-loop__growth">
    <LineChart series={series} xLabel="Request to the model" yLabel="Characters" height={200}
      formatX={value => Number.isInteger(value) ? String(value) : ""} formatY={value => formatCount(Math.round(value))} />
    <figcaption>Characters of message text in each request the lab's agent loop would send for these {data.steps.length === 1 ? "action" : `${data.steps.length} actions`}, rebuilt by the lab's own code from this run's saved pages: request 1 carries the instructions, the task and the first page; each later one adds an action and what came back.
      With every page sent, request {end + 1} holds {formatCount(every[end]!)} characters; with only the latest page (each older page replaced by a short note) it holds {formatCount(latest[end]!)}. A fixed script sends nothing to a model, so these are what the loop would send for the same actions. The tool descriptions, sent with every request, are not counted.</figcaption>
  </figure>;
}

function ModelCalls({ run }: { run: RunSummary }) {
  const loop = useQuery(agentLoopQuery(run.id));
  if (loop.isPending) return <Loading label="Reading your model's run" />;
  if (loop.isError) return <ErrorState error={loop.error} retry={() => void loop.refetch()} />;
  const counted = loop.data.calls.filter(call => call.prompt_tokens !== null);
  if (!counted.length) return null;
  return <div className="course-loop__model">
    <h3 className="course-loop__heading">Your newest run of this task by a model</h3>
    <p>{loop.data.model}, sending {loop.data.keep === "last" ? "only the latest page" : "every page"}. The prompt tokens Ollama reported for each call:</p>
    <ol className="course-feedback__list" aria-label="Prompt tokens of each model call">
      {counted.map(call => <li key={call.n}>Call {call.n}: <span className="num">{formatCount(call.prompt_tokens!)}</span> tokens</li>)}
    </ol>
    <p className="course-widget__note"><Link to={`/agents/browser?run=${run.id}`}>Open this run in the Agents lab</Link>, where the context inspector shows what each call held.</p>
  </div>;
}
