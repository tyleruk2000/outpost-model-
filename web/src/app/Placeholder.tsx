/** The not-found page and the page shown when a route fails to render. */

import { Link, useRouteError } from "react-router";
import { Page } from "../components/Page";
import { Empty, ErrorState } from "../components/StateViews";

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
