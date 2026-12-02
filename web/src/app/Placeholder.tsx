/** Stand-ins for screens that later steps of the build replace, and the not-found page. */

import { Link, useRouteError } from "react-router";
import { ExplainPanel } from "../components/ExplainPanel";
import { Page } from "../components/Page";
import { Empty, ErrorState } from "../components/StateViews";
import type { ExplainTopic } from "../content/explain";

export function PlaceholderPage({ title, lede, topic = "lab_overview" }: { title: string; lede: string; topic?: ExplainTopic }) {
  return (
    <Page title={title} lede={lede}>
      <Empty title="This screen arrives in a later step" hint="The lab is being built one screen at a time; this one is not written yet." />
      <ExplainPanel topic={topic} />
    </Page>
  );
}

export function NotFound({ destination = "/datasets", returnLabel = "Go to datasets" }: { destination?: string; returnLabel?: string }) {
  return (
    <Page title="Not found">
      <Empty title="There is no page here" hint="The address may be mistyped, or point to something that has gone." action={<Link to={destination}>{returnLabel}</Link>} />
    </Page>
  );
}

/** Shown in place of a screen that threw while rendering. */
export function RouteError() {
  const error = useRouteError();
  return (
    <Page title="Something went wrong">
      <ErrorState error={error} />
    </Page>
  );
}
