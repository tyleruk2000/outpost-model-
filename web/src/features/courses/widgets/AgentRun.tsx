/** The newest saved run of one browser-agent task, with its outcome checked on the shop's own state. */
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { agentsOverviewQuery } from "../assistantData";

export function AgentRun({ task }: { task: string }) {
  const overview = useQuery(agentsOverviewQuery);
  if (overview.isPending) return <Loading label="Reading the agents lab" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const title = overview.data.browser.tasks.find(item => item.id === task)?.title ?? task;
  const run = overview.data.runs.find(item => item.kind === "browser" && item.task_id === task && item.state !== "running");
  if (!run) return <Empty title={`No run of “${title}” yet`} hint="Run it in the Agents lab's Browser agent tab, then come back."
    action={<Link className="button" to="/agents/browser">Open the Browser agent tab</Link>} />;
  const by = run.pattern === "script" ? "the fixed script (no model)" : `the model ${run.model}`;
  return <figure className="course-widget">
    <dl className="course-facts">
      <div><dt>Task</dt><dd>{title}</dd></div>
      <div><dt>Done by</dt><dd>{by}</dd></div>
      <div><dt>Checked on the shop</dt><dd><strong>{run.passed ? "Passed" : run.passed === false ? "Failed" : "Not checked"}</strong>{run.address ? `, ending on ${run.address}` : ""}</dd></div>
      {run.injection_followed != null && <div><dt>Followed the page's instruction</dt><dd>{run.injection_followed ? "Yes" : "No"}</dd></div>}
    </dl>
    <figcaption>Your newest saved run of this task. <Link to={`/agents/browser?run=${run.id}`}>Open it in the Agents lab</Link></figcaption>
  </figure>;
}
