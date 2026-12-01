/**
 * The Explore screen (`/explore`): one checkpoint opened up, a prompt followed through
 * every stage of the model. This file picks the run from the address and shows the
 * screen's loading, empty and error states; `ExploreView` is the screen itself.
 */

import { useQuery } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { Link, Navigate, useSearchParams } from "react-router";
import { ArchiveNotice, archiveOffline } from "../storage/ArchiveNotice";
import { api } from "../../api/client";
import type { RunInfo } from "../../api/types";
import { runsQuery } from "../../api/queries";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { inspectEncoderPath } from "../embeddings/scratchLinks";
import { microscopePath } from "../microscope/paths";
import { shortId } from "../runs/queries";
import { findChatPoint, type ChatPoint } from "./chatPoint";
import { ExploreView } from "./ExploreView";
import { chooseRun, chooseStep, readParams, savedSteps, type ExploreParams } from "./state";
import "./explore.css";

const TITLE = "Explore";
const LEDE = "One checkpoint opened up: a prompt followed through every stage of the model, from its tokens to the odds of the next one.";

function ChatPointView({ point, params, run, runs }: { point: ChatPoint; params: ExploreParams; run: RunInfo; runs: RunInfo[] }) {
  const [edited, setEdited] = useState<string | null>(null);
  const verified = useQuery({
    queryKey: ["chat", "check-point", run.id, point.step, point.revision, point.ids, point.confirmed],
    queryFn: ({ signal }) => api.post<{ text: string }>("/api/chat/check-point", { run_id: run.id, step: point.step,
      revision: point.revision, ids: point.ids, confirm_private: point.confirmed }, { signal }),
    enabled: !!point.revision && !!point.ids, retry: false, gcTime: 0, refetchOnWindowFocus: false,
  });
  if (point.revision && point.ids) {
    if (verified.isError) return <ErrorState error={verified.error} retry={() => void verified.refetch()} />;
    if (!verified.data) return <Loading label="Checking the saved Chat checkpoint" />;
  }
  return <>{point.revision && <p className="note">Explore checked the recorded step on opening. Its panels calculate a fresh view using the currently available checkpoint.</p>}{!point.revision && <p className="note">This older reply did not record a checkpoint revision. Explore opens the saved step currently available.</p>}
    <ExploreView run={run} runs={runs} onMemoryPrompt={setEdited} params={{ ...params, ids: edited === null ? point.ids : null, text: edited ?? verified.data?.text ?? point.text }} /></>;
}

export function ExploreScreen() {
  const [search] = useSearchParams();
  const params = readParams(search);
  const runs = useQuery(runsQuery);

  const frame = (content: ReactNode, run?: RunInfo) => (
    <Page title={TITLE} guide="explore" lede={LEDE}
      actions={<Link className="button" to={microscopePath(run?.id, run ? chooseStep(run, params.step) ?? undefined : undefined)}>
        Open in Model microscope
      </Link>}>
      {content}
    </Page>
  );

  if (runs.isPending) return frame(<Loading label="Loading runs" />);
  if (runs.isError) return frame(<ErrorState error={runs.error} retry={() => void runs.refetch()} />);

  const selected = params.run === null ? undefined : runs.data.find((run) => run.id === params.run);
  if (selected?.kind === "embedding") {
    return <Navigate to={inspectEncoderPath(selected.id, search.get("step") ?? selected.checkpoints.at(-1))} replace />;
  }
  // Encoder inspection has its own controls, inputs and checkpoint selection.
  const promptRuns = runs.data.filter((run) => run.kind !== "embedding");
  const chatKey = search.get("chat");
  if (chatKey) {
    const point = findChatPoint(chatKey, params.run, params.step);
    if (!point) return frame(<Empty title="This Chat input is unavailable" hint="Open the token again from Chat in the same tab. Its text stays in memory." />);

  }
  const run = chooseRun(promptRuns, params.run);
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
  </>, run);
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
      run,
    );
  }
  const point = chatKey ? findChatPoint(chatKey, params.run, params.step) : null;
  return frame(<><ArchiveNotice run={run} />{point ? <ChatPointView key={chatKey} point={point} run={run} runs={promptRuns} params={params} />
    : <ExploreView run={run} runs={promptRuns} params={params} />}</>, run);
}
