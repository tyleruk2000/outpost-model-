/** The plan, controls, transfer lists and task board follow Outpost's Downloads and
 * tasks screen (MIT), using the lab's own data, navigation and teaching panels. */
import { ExplainPanel } from "../../components/ExplainPanel";
import { LearningGuide } from "../../components/LearningGuide";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { DownloadGroups } from "./DownloadLists";
import { DownloadPlanPanel } from "./DownloadPlan";
import { DownloadSettingsPanel } from "./DownloadSettings";
import { HubDownload } from "./HubDownload";
import { TaskList } from "./TaskList";
import { useDownloadsOverview } from "./queries";
import "./downloads.css";

export function DownloadsOverview() {
  const query = useDownloadsOverview();
  return <Page title="Downloads and tasks" lede="Follow files being fetched for datasets and work running on this machine.">
    {query.isPending && <Loading label="Loading downloads" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    <LearningGuide topic="downloads" />
    <div className="dl-overview__activity">
      {query.data && <div className="dl-overview__groups"><DownloadGroups lists={query.data} /></div>}
      <TaskList />
    </div>
    {query.data && <>
      <HubDownload />
      <DownloadPlanPanel />
      <DownloadSettingsPanel lists={query.data} />
    </>}
    <ExplainPanel topic="downloads" />
  </Page>;
}
