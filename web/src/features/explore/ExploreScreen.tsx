/**
 * The Explore screen (`/explore`): one checkpoint opened up, a prompt followed through
 * every stage of the model. This file picks the run from the address and shows the
 * screen's loading, empty and error states; `ExploreView` is the screen itself.
 */

import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import { ArchiveNotice, archiveOffline } from "../storage/ArchiveNotice";
import { runsQuery } from "../../api/queries";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { shortId } from "../runs/queries";
import { ExploreView } from "./ExploreView";
import { chooseRun, readParams, savedSteps } from "./state";
import "./explore.css";

const TITLE = "Explore";
const LEDE = "One checkpoint opened up: a prompt followed through every stage of the model, from its tokens to the odds of the next one.";

export function ExploreScreen() {
  const [search] = useSearchParams();
  const params = readParams(search);
  const runs = useQuery(runsQuery);

  const frame = (content: ReactNode) => (
    <Page title={TITLE} guide="explore" lede={LEDE}>
      {content}
    </Page>
  );

  if (runs.isPending) return frame(<Loading label="Loading runs" />);
  if (runs.isError) return frame(<ErrorState error={runs.error} retry={() => void runs.refetch()} />);

  const run = chooseRun(runs.data, params.run);
  if (!run) {
    if (params.run !== null) {
      return frame(
        <Empty
          title="No such run"
          hint={`There is no run ${params.run}; it may have been deleted.`}
          action={
            <Link className="button" to="/explore">
              Open the newest run
            </Link>
          }
        />,
      );
    }
    return frame(
      <Empty
        title="Nothing to explore yet"
        hint="Explore opens a checkpoint, a model saved part-way through or at the end of a training run. Train a model, and once it has saved its first checkpoint it can be opened here."
        action={
          <Link className="button button--primary" to="/train">
            Train a model
          </Link>
        }
      />,
    );
  }
  if (archiveOffline(run)) return frame(<>
    <ArchiveNotice run={run} />
    <Link to="/runs">Choose another run</Link>
  </>);
  if (savedSteps(run).length === 0) {
    return frame(
      <Empty
        title="No checkpoint yet"
        hint={`Run ${shortId(run.id)} has not saved a checkpoint yet. One is saved every so often while it trains, and when it stops or ends.`}
        action={
          <Link className="button" to={`/runs/${encodeURIComponent(run.id)}`}>
            Watch the run
          </Link>
        }
      />,
    );
  }
  return frame(<><ArchiveNotice run={run} /><ExploreView run={run} runs={runs.data} params={params} /></>);
}
