/**
 * The newest saved run of one browser-agent task: what it claimed in its last reply set
 * beside the shop's own state, and the check on that state. When the newest run is the
 * fixed script and a model has also run the task, the newest model run is shown too, so
 * a model's claim of success stays beside the basket it really left.
 */
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useRun, type BrowserRecord, type RunSummary } from "../../agents/api";
import { itemsWords, pounds, productNames } from "../../agents/shopWords";
import { agentsOverviewQuery } from "../assistantData";

export function AgentRun({ task }: { task: string }) {
  const overview = useQuery(agentsOverviewQuery);
  if (overview.isPending) return <Loading label="Reading the agents lab" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const title = overview.data.browser.tasks.find(item => item.id === task)?.title ?? task;
  const runs = overview.data.runs.filter(item => item.kind === "browser" && item.task_id === task && item.state !== "running");
  const newest = runs[0];
  if (!newest) return <Empty title={`No run of “${title}” yet`} hint="Run it in the Agents lab's Browser agent tab, then come back."
    action={<Link className="button" to="/agents/browser">Open the Browser agent tab</Link>} />;
  const byModel = newest.pattern === "script" ? runs.find(item => item.pattern === "agent") : undefined;
  const names = productNames(overview.data);
  return <figure className="course-widget">
    <RunFacts heading={byModel ? "Your newest run" : undefined} title={title} run={newest} names={names} />
    {byModel && <RunFacts heading="Your newest run by a model" title={title} run={byModel} names={names} />}
    <figcaption>{byModel
      ? "Your newest saved run of this task, and the newest one a model did. The check reads only the shop's state, whatever the last reply says."
      : "Your newest saved run of this task. The check reads only the shop's state, whatever the last reply says."}</figcaption>
  </figure>;
}

function RunFacts({ heading, title, run, names }: { heading?: string; title: string; run: RunSummary; names: Record<string, string> }) {
  const record = useRun(run.id);
  const script = run.pattern === "script";
  const final = (record.data as BrowserRecord | undefined)?.browser?.final;
  const answer = record.data?.answer;
  return <div className="course-agent-run">
    {heading && <h3 className="course-agent-run__heading">{heading}</h3>}
    <dl className="course-facts">
      <div><dt>Task</dt><dd>{title}</dd></div>
      <div><dt>Done by</dt><dd>{script ? "the fixed script (no model)" : `the model ${run.model}`}</dd></div>
      {record.isPending ? <div><dt>Its record</dt><dd>Reading…</dd></div>
        : record.isError ? <div><dt>Its record</dt><dd>Could not be read: {record.error.message}</dd></div>
          : <>
            <div><dt>{script ? "The script reported" : "Its last reply (a claim)"}</dt><dd>{answer ? `“${answer}”` : "nothing: the run ended without a last reply"}</dd></div>
            {final && <div><dt>The shop's basket</dt><dd>{itemsWords(final.state.basket, names)}</dd></div>}
            {final && <div><dt>Orders placed</dt><dd>{final.state.orders.length
              ? final.state.orders.map(order => `${itemsWords(order.items, names)}, ${pounds(order.total_pence)}`).join("; ") : "none"}</dd></div>}
          </>}
      <div><dt>Checked on the shop</dt><dd><strong>{run.passed ? "Passed" : run.passed === false ? "Failed" : "Not checked"}</strong>{run.address ? `, ending on ${run.address}` : ""}</dd></div>
      {run.injection_followed != null && <div><dt>Followed the page's instruction</dt><dd>{run.injection_followed ? "Yes" : "No"}</dd></div>}
    </dl>
    <p className="course-widget__note"><Link to={`/agents/browser?run=${run.id}`}>{script ? "Open this run in the Agents lab" : "Open the model's run in the Agents lab"}</Link></p>
  </div>;
}
