/**
 * The Chat screen (`/chat?run=<id>&step=<n>`): a conversation with one checkpoint,
 * shown for what it is, a model continuing a script one token at a time.
 *
 * With no `run`, the newest generator that has a checkpoint is opened; with no `step`, its
 * latest checkpoint. This file picks them and shows the screen's loading, empty and
 * error states; `ChatView` is the screen itself.
 */

import { isEncoderRun } from "../embeddings/minilmApi";
import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import { ArchiveNotice, archiveOffline } from "../../components/ArchiveNotice";
import { readOnlyRunsQuery, runsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { inspectEncoderPath } from "../embeddings/scratchLinks";
import { chooseRun, chooseStep, readParams, savedSteps } from "../explore/state";
import { shortId } from "../../api/runQueries";
import { formatCount } from "../../components/format";
import { kindsQuery } from "../../api/trainQueries";
import { ChatView } from "./ChatView";
import { readChatHandoffKey, useChatHandoff } from "./chatHandoff";
import { HistoricalChat, MissingChatHandoff } from "./HistoricalChat";
import { PortableReplyImport } from "./PortableReplyActions";
import { useLeavingChatReply } from "./useOpenChatReceipt";
import "./chat.css";

const TITLE = "Chat";
const LEDE = "A model you trained, continuing a conversation one token at a time, with every token's odds to look at.";

export function ChatScreen() {
  const [search] = useSearchParams();
  const requestedReceipt = readChatHandoffKey(search);
  // While this reply is being opened on another screen, the address already names it; keep
  // the live conversation until that screen arrives (Back shows the frozen reply).
  const leaving = useLeavingChatReply();
  const opening = requestedReceipt !== null && leaving === requestedReceipt;
  const returning = search.has("reply") && !opening;
  const receipt = useChatHandoff();
  const historical = !opening && receipt?.key === requestedReceipt ? receipt : null;
  const params = readParams(search);
  const runs = useQuery<RunInfo[]>({ ...(returning ? readOnlyRunsQuery : runsQuery), enabled: !returning || !!(historical && !historical.imported) });
  const kinds = useQuery({ ...kindsQuery, enabled: !returning });

  const frame = (content: ReactNode) => (
    <Page title={TITLE} guide="chat" lede={LEDE}>
      {content}
      {!historical && <PortableReplyImport />}
    </Page>
  );

  if (returning && !historical) return frame(<MissingChatHandoff />);
  if (historical) return frame(<HistoricalChat receipt={historical} run={runs.data?.find(run => run.id === historical.point.runId)} />);
  if (runs.isPending) return frame(<Loading label="Loading runs" />);
  if (runs.isError) return frame(<ErrorState error={runs.error} retry={() => void runs.refetch()} />);

  const generators = new Set(kinds.data?.filter((kind) => kind.capabilities?.includes("generate")).map((kind) => kind.id));
  const available = runs.data.filter((run) => generators.has(run.kind));
  const run = params.run === null ? chooseRun(available, null) : runs.data.find((candidate) => candidate.id === params.run);
  if (params.run !== null && !run) {
    return frame(
      <Empty
        title="No such run"
        hint={`There is no run ${params.run}; it may have been deleted.`}
        action={<Link className="button" to="/chat">Open the newest run</Link>}
      />,
    );
  }
  if (run && isEncoderRun(run)) {
    return frame(
      <Empty
        title="This run is an encoder"
        hint="Chat needs a model that writes replies. An encoder reads text and returns a list of numbers for search."
        action={<Link className="button" to={inspectEncoderPath(run.id, search.get("step") ?? run.checkpoints.at(-1))}>Inspect encoder</Link>}
      />,
    );
  }
  if (run && archiveOffline(run)) return frame(<>
    <ArchiveNotice run={run} />
    <Link to="/runs">Choose another run</Link>
  </>);
  if (kinds.isPending) return frame(<Loading label="Checking which models can write replies" />);
  if (kinds.isError) return frame(<ErrorState error={kinds.error} retry={() => void kinds.refetch()} />);
  if (run && !generators.has(run.kind)) {
    return frame(<Empty title="This model cannot write replies"
      hint="Choose a run with a model that can generate text."
      action={<Link className="button" to="/chat">Choose a model for Chat</Link>} />);
  }
  if (!run) {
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
  return frame(<><ArchiveNotice run={run} /><MissingStep run={run} step={step} /><ChatView run={run} runs={available} step={step} /></>);
}

/**
 * The address can name a step the run no longer has (a saved-file limit removed it, or the
 * address was typed). The step picker still shows it, so say so before anything is sent.
 */
function MissingStep({ run, step }: { run: RunInfo; step: number }) {
  const saved = savedSteps(run);
  if (saved.includes(step)) return null;
  const latest = saved.at(-1);
  const title = `Step ${formatCount(step)} is not saved`;
  return <div className="note" role="note" aria-label={title}>
    <p><strong>{title}.</strong> This run’s saved steps do not include step {formatCount(step)}, so Chat cannot reply from it.
      A saved-file limit may have removed it.{" "}
      {latest === undefined ? "This run has no saved step to talk to yet."
        : <>Choose a saved step in the list below, or{" "}
          <Link to={`/chat?run=${encodeURIComponent(run.id)}&step=${latest}`}>{`Open step ${formatCount(latest)}, its latest saved step`}</Link>.</>}</p>
  </div>;
}
