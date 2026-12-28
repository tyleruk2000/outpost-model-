/**
 * A dataset build's stages as a process flow (lab-e5i phase 5), drawn by `buildFlow` from the
 * build's saved report. While it builds, the page follows the build's live progress events
 * (as `BuildProgress` does) and reads the dataset again each time they move to another stage,
 * which is when the server has written the stage's start into the report; the ready or failed
 * event reads it a last time (`api/events.ts`). Listening stops when the page unmounts.
 */
import { useQueryClient } from "@tanstack/react-query";
import { useMemo, useRef, useState } from "react";
import { datasetQuery } from "../../api/datasetQueries";
import { useLiveEvents } from "../../api/events";
import type { DatasetInfo } from "../../api/types";
import { formatReading } from "../../components/format";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { buildFlow } from "./buildFlow";
import { type BuildStage, stageWhat } from "./buildStages";

/** An offset on the build's clock: in ms below a second (as the boxes), so 0.15 ms is not "0.000146 s". */
const offset = (ms: number) => ms < 1000 ? `${formatReading(ms)} ms` : `${formatReading(ms / 1000)} s`;

/** While a build goes: read the dataset again each time its progress moves to another stage. Mounted only then. */
function FollowBuild({ id }: { id: string }) {
  const client = useQueryClient();
  const lastStage = useRef<string | null>(null);
  useLiveEvents(event => {
    if (event.type !== "dataset.progress" || event.dataset_id !== id || event.stage === lastStage.current) return;
    lastStage.current = event.stage;
    void client.invalidateQueries({ queryKey: datasetQuery(id).queryKey, exact: true });
  });
  return null;
}

export function BuildStagesFlow({ dataset }: { dataset: DatasetInfo }) {
  const flow = useMemo(() => buildFlow(dataset), [dataset]);
  const building = dataset.status === "building";
  const [selected, setSelected] = useState<string | null>(null);
  if (!flow) return null;
  const report = dataset.build_report!;
  const chosen = selected ?? flow.nodes.find(n => n.state === "running" || n.state === "failed" || n.state === "stopped")?.id ?? null;
  return <>{building && <FollowBuild id={dataset.id} />}<ProcessFlow label="The stages of this build" record={flow} selected={chosen} onSelect={setSelected}
    detail={node => {
      const stage = report.stages.find(s => s.stage === node.id);
      return <>
        <p className="section__note">{stageWhat(node.id as BuildStage, report.processor)}</p>
        {stage ? <p className="section__note">Started {offset(stage.start_ms)} after the build began; {stage.end_ms != null ? `ended after ${offset(stage.end_ms)}`
          : building ? "no end recorded yet" : "no end was recorded"}.</p>
          : <p className="section__note">{building ? "Not started yet: the code runs it after the stages above." : "Not reached: the build ended before it."}</p>}
      </>;
    }} /></>;
}
