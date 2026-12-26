import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { ResourceList } from "../../components/SeeElsewhere";
import { Empty } from "../../components/StateViews";
import { resources } from "../../content/resources";
import "./resources.css";

export function Resources() {
  const groups = [...new Set(resources.map((entry) => entry.group))];
  return (
    <Page title="Resources" guide="resources" lede="Other places to try a model, inspect a network or compare training runs. External links open the named site in a new tab. Local practice links bring you back to the lab.">
      {groups.length > 0 && <p className="section__note">Each group lists tools for the same kind of work. A card says what you can try and when it may help. The date says when the linked page was read for this catalogue. It gives no live status or performance rating.</p>}
      {groups.length === 0 ? <Empty title="No resources listed yet" /> : <div className="resource-groups">{groups.map((group) => (
        <section key={group} className="resource-group" aria-label={group}>
          <h2 className="section__title">{group}</h2>
          <ResourceList entries={resources.filter((entry) => entry.group === group)} />
        </section>
      ))}</div>}
      <p className="section__note">These are optional external references. Opening this page does not contact them or send your text. The lab’s own lessons remain available offline.</p>
      <ExplainPanel topic="resources" />
    </Page>
  );
}
