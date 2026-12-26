/**
 * A recorded result of the example picture, for someone who has not run CLIPSeg here yet
 * (or cannot: a computer without `sandbox-exec`). It is run f14 of the measurement record,
 * `runtime/hub_models/measurement.json`, made on the owner's Mac on 21 December 2026:
 * `fixtures/recorded-example-run.json` is the route's reply then, and its 1,486,848 bytes
 * of scores, `fixtures/recorded-example-maps.f32`, are fetched from the lab's own page files
 * only when the person opens it. The lab does not ship the picture, so only the masks are
 * drawn, at its size. Labelled as recorded throughout: it is not a run on this computer.
 */
import { useQuery } from "@tanstack/react-query";
import { useId } from "react";
import { ErrorState, Loading } from "../../components/StateViews";
import mapsUrl from "./fixtures/recorded-example-maps.f32?url";
import recorded from "./fixtures/recorded-example-run.json";
import { scoresFromBytes } from "./maskMaths";
import { MEASURED } from "./measured";
import { Result } from "./RunStep";
import type { HubLessonStatus, RunResult } from "../../api/types/hubLesson";

const LABEL = `Recorded, not run now: ${MEASURED.charAt(0).toLowerCase()}${MEASURED.slice(1)}, through step 3 with the example picture and its three phrases`;

export default function RecordedExample({ examplePicture }: { examplePicture: HubLessonStatus["example_picture"] }) {
  const heading = useId();
  const scores = useQuery({
    queryKey: ["hub-lesson", "recorded-example"],
    queryFn: async ({ signal }) => {
      const response = await fetch(mapsUrl, { signal });
      if (!response.ok) throw new Error(`The recorded scores could not be read from the lab’s page files (HTTP ${response.status}).`);
      return scoresFromBytes(await response.arrayBuffer());
    },
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
  });
  return <section className="hub-recorded__body" aria-labelledby={heading}>
    <h4 id={heading}>A recorded result of the example picture</h4>
    <p>{LABEL}.</p>
    {scores.isPending ? <Loading label="Reading the recorded scores" />
      : scores.isError ? <ErrorState error={scores.error} retry={() => void scores.refetch()} />
      : <Result run={recorded.result as unknown as RunResult} examplePicture={examplePicture} onClear={null}
        recorded={LABEL} recordedScores={scores.data} />}
  </section>;
}
