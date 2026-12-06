/** The Agents lab browser agent's own system prompt, or the warning sentence it can add, read from the lab now. */
import { useQuery } from "@tanstack/react-query";
import { ErrorState, Loading } from "../../../components/StateViews";
import { agentsOverviewQuery } from "../assistantData";

export function AgentInstructions({ show }: { show: "system" | "warning" }) {
  const overview = useQuery(agentsOverviewQuery);
  if (overview.isPending) return <Loading label="Reading the agents lab" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const text = show === "system" ? overview.data.browser.system : overview.data.browser.warning.trim();
  return <figure className="course-widget">
    <blockquote className="course-quote">{text}</blockquote>
    <figcaption>{show === "system"
      ? "The system message the Agents lab's browser agent sends before every task, word for word (server/modellab/agents/browser_runs.py, SYSTEM)."
      : "The one sentence Warn the model about page text adds to the end of those instructions (browser_runs.py, WARNING)."}</figcaption>
  </figure>;
}
