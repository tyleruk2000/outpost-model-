import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useSyncExternalStore } from "react";
import { readOnlyRunsQuery } from "../../api/queries";
import { savedSteps } from "../explore/index.state";
import { datasetQuery } from "../../api/datasetQueries";
import { clearLesson, readLesson, subscribeLesson } from "./session";

/** Keep source revocation active even when the learner visits another screen. */
export function LessonGuard() {
  const lesson = useSyncExternalStore(subscribeLesson, readLesson);
  const identity = lesson?.targets.dataset;
  const dataset = useQuery({ ...datasetQuery(identity?.id ?? ""), enabled: !!identity?.id,
    refetchOnMount: "always", refetchOnWindowFocus: "always", refetchOnReconnect: "always" });
  const runs = useQuery({ ...readOnlyRunsQuery, enabled: !!lesson, refetchOnMount: "always", refetchOnWindowFocus: "always", refetchOnReconnect: "always" });
  useLayoutEffect(() => {
    if (!lesson) return;
    const run = runs.data?.find(value => value.id === lesson.observation.selection.runId);
    if (runs.isError || (runs.isSuccess && (!run || !savedSteps(run).includes(lesson.observation.selection.step)))) { clearLesson(); return; }
    if (!identity) return;
    if (dataset.isError || (dataset.data?.private && !lesson.observation.selection.confirmPrivate) ||
        (identity.current_fingerprint && dataset.data?.fingerprint && identity.current_fingerprint !== dataset.data.fingerprint)) clearLesson();
  }, [lesson, identity, dataset.data, dataset.isError, runs.data, runs.isSuccess, runs.isError]);
  return null;
}
