/**
 * The Chat screen (`/chat?run=<id>&step=<n>`): a conversation with one checkpoint,
 * shown for what it is, a model continuing a script one token at a time.
 *
 * With no `run`, the newest run that has a checkpoint is opened; with no `step`, its
 * latest checkpoint. This file picks them and shows the screen's loading, empty and
 * error states; `ChatView` is the screen itself.
 */

import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import { ArchiveNotice, archiveOffline } from "../storage/ArchiveNotice";
import { runsQuery } from "../../api/queries";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { chooseRun, chooseStep, readParams } from "../explore/state";
import { shortId } from "../runs/queries";
import { ChatView } from "./ChatView";
import "./chat.css";

const TITLE = "Chat";
const LEDE = "A model you trained, continuing a conversation one token at a time, with every token's odds to look at.";

export function ChatScreen() {
  const [search] = useSearchParams();
  const params = readParams(search);
  const runs = useQuery(runsQuery);

  const frame = (content: ReactNode) => (
    <Page title={TITLE} guide="chat" lede={LEDE}>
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
            <Link className="button" to="/chat">
              Open the newest run
            </Link>
          }
        />,
      );
    }
    return frame(
      <Empty
        title="No model to talk to yet"
        hint="Chat talks to a checkpoint, a model saved part-way through or at the end of a training run. Train a model, and once it has saved its first checkpoint you can talk to it here."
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
  const step = chooseStep(run, params.step);
  if (step === null) {
    return frame(
      <Empty
        title="No checkpoint yet"
        hint={`Run ${shortId(run.id)} has not saved a checkpoint yet. One is saved every so often while it trains, and when it stops or ends.`}
        action={
          <>
            <Link className="button" to={`/runs/${encodeURIComponent(run.id)}`}>
              Watch the run
            </Link>{" "}
            <Link className="button" to="/train">
              Train a model
            </Link>
          </>
        }
      />,
    );
  }
  return frame(<><ArchiveNotice run={run} /><ChatView run={run} runs={runs.data} step={step} /></>);
}
