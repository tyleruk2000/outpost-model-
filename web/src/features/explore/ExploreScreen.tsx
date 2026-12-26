/**
 * The Explore screen (`/explore`): one checkpoint opened up, a prompt followed through
 * every stage of the model. This file picks the run from the address and shows the
 * screen's loading, empty and error states; `ExploreView` is the screen itself.
 */

import { GlossedText } from "../../components/GlossedText";
import { isEncoderRun } from "../embeddings/minilmApi";
import { useQuery } from "@tanstack/react-query";
import { type ReactNode } from "react";
import { Link, Navigate, useSearchParams } from "react-router";
import { ArchiveNotice, archiveOffline } from "../../components/ArchiveNotice";
import type { RunInfo } from "../../api/types";
import { runsQuery } from "../../api/queries";
import { LearningGuide } from "../../components/LearningGuide";
import { guideForScreen } from "../../content/guideSlugs";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { inspectEncoderPath } from "../embeddings/scratchLinks";
import { microscopePath, microscopeSearch } from "../microscope/paths";
import { shortId } from "../../api/runQueries";
import { MissingChatHandoff } from "../chat/HistoricalChat";
import { ExploreView } from "./ExploreView";
import { RecordedExplore } from "./RecordedExplore";
import { chooseRun, chooseStep, readParams, savedSteps } from "./state";
import "./explore.css";

const TITLE = "Explore";
const LEDE = "One checkpoint opened up: a prompt followed through every stage of the model, from its tokens to the odds of the next one.";

export function ExploreScreen() {
  const [search] = useSearchParams();
  if (search.has("reply")) return <RecordedExplore />;
  if (search.has("chat")) return <Page title={TITLE} guide="explore"><MissingChatHandoff /></Page>;
  return <PromptExplore />;
}

function PromptExplore() {
  const [search] = useSearchParams();
  const params = readParams(search);
  const runs = useQuery(runsQuery);

  const frame = (content: ReactNode, run?: RunInfo) => {
    const step = run ? chooseStep(run, params.step) ?? undefined : undefined;
    const architecture = run?.kind === "gpt" && step !== undefined && savedSteps(run).includes(step) && !archiveOffline(run)
      ? microscopeSearch({ runId: run.id, step, view: "architecture" }) : undefined;
    // The step's lesson comes after the panels here, not before them as on other steps:
    // the Pipeline row already draws the same stages with this prompt's real numbers,
    // and the first panel's picture should be in the first screen (at 1440 x 900 the
    // lesson first pushed the odds bars to about 1,165 px).
    // The guide's link stays in the header, before the panels, though the lesson that
    // also links it comes after them.
    return <Page title={TITLE} lede={<><GlossedText text={LEDE} terms={[["checkpoint", "Checkpoint"], ["tokens", "Token"]]} /> <Link to={guideForScreen.explore}>Read the guide to this screen</Link>.</>}
      actions={<>
        {architecture && <Link className="button" to={`/microscope?${architecture}`}>Open model architecture</Link>}
        <Link className="button" to={microscopePath(run?.id, step)}>Open in Model microscope</Link>
      </>}>
      {content}
      <LearningGuide topic="explore" />
    </Page>;
  };

  if (runs.isPending) return frame(<Loading label="Loading runs" />);
  if (runs.isError) return frame(<ErrorState error={runs.error} retry={() => void runs.refetch()} />);

  const selected = params.run === null ? undefined : runs.data.find((run) => run.id === params.run);
  if (selected && isEncoderRun(selected)) {
    return <Navigate to={inspectEncoderPath(selected.id, search.get("step") ?? selected.checkpoints.at(-1))} replace />;
  }
  // Encoder inspection has its own controls, inputs and checkpoint selection.
  const promptRuns = runs.data.filter((run) => !isEncoderRun(run));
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
  return frame(<><ArchiveNotice run={run} /><ExploreView run={run} runs={promptRuns} params={params} /></>, run);
}
