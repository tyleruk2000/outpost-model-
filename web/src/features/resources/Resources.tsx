import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { ResourceList } from "../../components/SeeElsewhere";
import { Empty } from "../../components/StateViews";
import { resources } from "./catalogue";
import "./resources.css";

export function Resources() {
  const groups = [...new Set(resources.map((entry) => entry.group))];
  return (
    <Page title="Resources" guide="resources" lede="Other places to try a model, inspect a network or compare training runs. Each link opens the named site in a new tab.">
      {groups.length === 0 ? <Empty title="No resources listed yet" /> : <div className="resource-groups">{groups.map((group) => (
        <section key={group} className="resource-group" aria-label={group}>
          <h2 className="section__title">{group}</h2>
          <ResourceList entries={resources.filter((entry) => entry.group === group)} />
        </section>
      ))}</div>}
      <ExplainPanel topic="resources" />
    </Page>
  );
}
