/**
 * What the Agents lab's browser agent sends a model for a task, message by message with
 * each role (`POST /api/courses/agent-request`): the lab's own loop, run on an unsaved copy
 * of the shop with a stand-in for the model that asks for the task's first scripted
 * action, then for none. `first` shows the first request; `second` the one after that
 * action, with the earlier messages folded away.
 */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../../api/client";
import { ErrorState, Loading } from "../../../components/StateViews";

export interface AgentMessage { role: string; content: string; tool_name?: string; tool_calls?: { function: { name: string; arguments: Record<string, unknown> } }[] }
export interface AgentRequests { task: { id: string; title: string; goal: string; start: string }; requests: AgentMessage[][] }

export const agentRequestQuery = (task: string) => ({
  queryKey: ["courses", "agent-request", task] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.post<AgentRequests>("/api/courses/agent-request", { task_id: task }, { signal }),
  staleTime: Infinity,
  retry: false,
});

const asked = (message: AgentMessage) => (message.tool_calls ?? []).map(call => `${call.function.name}(${JSON.stringify(call.function.arguments)})`).join(", ");

function Message({ message, place }: { message: AgentMessage; place: number }) {
  return <li className="course-request__message">
    <p className="course-request__role"><span className="num">{place}</span> <strong>{message.role}</strong>{message.tool_name ? `, the result of ${message.tool_name}` : ""}</p>
    {message.content ? <pre className="course-pre">{message.content}</pre> : null}
    {message.tool_calls?.length ? <p>No text; it asks for the tool <code>{asked(message)}</code>.</p> : null}
  </li>;
}

export function AgentRequest({ task, show }: { task: string; show: "first" | "second" }) {
  const query = useQuery(agentRequestQuery(task));
  if (query.isPending) return <Loading label="Building the agent's requests" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  const { requests, task: about } = query.data;
  const request = requests[show === "first" ? 0 : 1] ?? [];
  const before = show === "second" ? (requests[0]?.length ?? 0) : 0;
  return <figure className="course-widget">
    {before > 0 && <details className="course-details">
      <summary>Messages 1 to {before}: the same {requests[0]!.map(message => message.role).join(" and ")} messages as the first request</summary>
      <ol className="course-request">{request.slice(0, before).map((message, index) => <Message key={index} message={message} place={index + 1} />)}</ol>
    </details>}
    <ol className="course-request" start={before + 1} aria-label={show === "first" ? "The first request, message by message" : "The messages the second request adds"}>
      {request.slice(before).map((message, index) => <Message key={index} message={message} place={before + index + 1} />)}
    </ol>
    <figcaption>{show === "first"
      ? `The first request the Agents lab's browser agent sends a model for “${about.title}”: ${request.length} messages, one list. `
      : `The second request for “${about.title}”, after the model's first reply asked for one action and the host did it: ${request.length} messages. `}
      Built by the lab's own agent loop (server/modellab/agents/browser_runs.py, agent) on an unsaved copy of the shop, with the Browser agent tab's starting settings; in place of a model, a stand-in asked for the fixed script's first action. No model was called.</figcaption>
  </figure>;
}
