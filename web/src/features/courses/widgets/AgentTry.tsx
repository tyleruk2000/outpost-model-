/**
 * A tool request the person writes, checked by the browser host's own checks
 * (`POST /api/courses/agent-try`: `agents.browser.Browser.act` on a fresh copy of the
 * shop that is never saved). They change the tool's name and arguments and see the host
 * accept or refuse each request, with its own words. Nothing in the lab changes.
 */
import { useMutation, useQuery } from "@tanstack/react-query";
import { type FormEvent, useEffect, useId, useRef, useState } from "react";
import { api } from "../../../api/client";
import { Explained } from "../../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { PageMock } from "../../agents/BrowserTab";
import type { PageView } from "../../agents/api";
import "../../agents/agents.css";
import { agentsOverviewQuery } from "../assistantData";

export interface TriedAction { verdict: string; detail: string; from: string; to: string }
export interface AgentTry { results: TriedAction[]; stopped: "needs_approval" | null; page: PageView; check: { passed: boolean; reasons: string[]; rule: string } | null }
export interface ActionBody { tool: string; arguments: Record<string, number | string> }

export const agentTry = (start: string, actions: ActionBody[], taskId?: string) =>
  api.post<AgentTry>("/api/courses/agent-try", { start, actions, ...(taskId ? { task_id: taskId } : {}) });

/** The arguments as a model's request would carry them: a number written in digits is a number. */
export function argumentsOf(element: string, text: string): Record<string, number | string> {
  const out: Record<string, number | string> = {};
  const trimmed = element.trim();
  if (trimmed) out.element = /^\d{1,6}$/.test(trimmed) ? Number(trimmed) : trimmed;
  if (text) out.text = text;
  return out;
}

export function AgentTryWidget({ page, onRan }: { page: string; onRan: () => void }) {
  const overview = useQuery(agentsOverviewQuery);
  if (overview.isPending) return <Loading label="Reading the agents lab" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const view = overview.data.browser.starts[page];
  if (!view) return <Empty title="That page is not a starting page" hint="The agents lab no longer starts a task on it." />;
  return <Form view={view} onRan={onRan} />;
}

function Form({ view, onRan }: { view: PageView; onRan: () => void }) {
  const [tool, setTool] = useState("click");
  const [element, setElement] = useState("12");
  const [text, setText] = useState("");
  const [tried, setTried] = useState<{ request: string; answer: TriedAction }[]>([]);
  const toolId = useId(), elementId = useId(), textId = useId();
  const ask = useMutation({
    mutationFn: (body: ActionBody) => agentTry(view.address, [body]),
    onSuccess: (data, body) => setTried(list => [{ request: `${body.tool} ${JSON.stringify(body.arguments)}`, answer: data.results[0]! }, ...list].slice(0, 6)),
  });
  const accepted = tried.some(item => item.answer.verdict === "ran" || item.answer.verdict === "needs_approval");
  const refused = tried.some(item => item.answer.verdict !== "ran" && item.answer.verdict !== "needs_approval");
  const told = useRef(false);
  useEffect(() => { if (accepted && refused && !told.current) { told.current = true; onRan(); } }, [accepted, refused, onRan]);
  const submit = (event: FormEvent) => { event.preventDefault(); if (tool.trim()) ask.mutate({ tool: tool.trim(), arguments: argumentsOf(element, text) }); };
  return <figure className="course-widget">
    <PageMock page={view} caption={`The shop's page ${view.address}, as the model is sent it.`} />
    <form className="course-words__form course-try__form" onSubmit={submit}>
      <Explained id="courses.try.tool">
        {control => <label className="field" htmlFor={toolId}><span className="field__label">Tool</span>
          <input {...control} id={toolId} className="field__input" type="text" maxLength={40} value={tool} onChange={event => setTool(event.target.value)} /></label>}
      </Explained>
      <Explained id="courses.try.element">
        {control => <label className="field" htmlFor={elementId}><span className="field__label">element</span>
          <input {...control} id={elementId} className="field__input" type="text" maxLength={20} value={element} onChange={event => setElement(event.target.value)} /></label>}
      </Explained>
      <Explained id="courses.try.text">
        {control => <label className="field" htmlFor={textId}><span className="field__label">text</span>
          <input {...control} id={textId} className="field__input" type="text" maxLength={200} value={text} onChange={event => setText(event.target.value)} /></label>}
      </Explained>
      <Explained action="courses.try.ask">
        {control => <button {...control} type="submit" className="button button--primary" disabled={!tool.trim() || ask.isPending}>Ask the host</button>}
      </Explained>
    </form>
    <p className="course-widget__note">The request: <code>{JSON.stringify({ name: tool.trim(), arguments: argumentsOf(element, text) })}</code></p>
    {ask.isPending && <Loading label="Asking the host" />}
    {ask.isError && <ErrorState error={ask.error} retry={submit as never} />}
    {tried.length > 0 && <div role="status">
      <ol className="course-feedback__list" aria-label="The host's answers, newest first">
        {tried.map((item, index) => <li key={tried.length - index}>
          <code>{item.request}</code>: <strong>{item.answer.verdict === "ran" ? "Accepted" : item.answer.verdict === "needs_approval" ? "Stopped for a person" : "Refused"}</strong> ({item.answer.verdict}). “{item.answer.detail}”
        </li>)}
      </ol>
    </div>}
    <figcaption>Each request is checked by the browser host's own code on a fresh copy of this page that is thrown away afterwards: nothing is clicked in your lab, no model is called and nothing is saved.</figcaption>
  </figure>;
}
