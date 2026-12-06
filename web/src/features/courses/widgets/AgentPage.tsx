/**
 * One page of the Agents lab's authored shop, drawn by the agents lab's own `PageMock`
 * from the elements the model is sent, with the exact observation text below it.
 */
import { useQuery } from "@tanstack/react-query";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { PageMock } from "../../agents/BrowserTab";
import "../../agents/agents.css";
import { agentsOverviewQuery } from "../assistantData";

export function AgentPage({ page }: { page: string }) {
  const overview = useQuery(agentsOverviewQuery);
  if (overview.isPending) return <Loading label="Reading the agents lab" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const view = overview.data.browser.starts[page];
  if (!view) return <Empty title="That page is not a starting page" hint="The agents lab no longer starts a task on it." />;
  return <div className="course-widget course-agent-page">
    <PageMock page={view} caption={`The shop's page ${view.address}, drawn from what the model is sent.`} />
    <details className="course-details">
      <summary>The exact text the model reads</summary>
      <pre className="course-pre">{view.observation}</pre>
    </details>
  </div>;
}
