/**
 * One real weight and its gradient, before it moves: the weight with the largest gradient
 * in the update the one-update widget replays (`oneUpdateQuery`, the same request, so the
 * two steps read the same update). Where it went is the step's prediction to reveal
 * (`weightMovesView`).
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { RunInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { replayFrom } from "../labData";
import { figure, oneUpdateQuery } from "./OneUpdate";

export function WeightGradientWidget({ run }: { run: RunInfo }) {
  const [asked, setAsked] = useState(false);
  const query = oneUpdateQuery(run);
  const result = useQuery({ ...query, enabled: asked });
  // Taken already on the previous step: the same update, read from the cache.
  const cached = useQuery({ ...query, enabled: false });
  const data = result.data ?? cached.data;
  const from = replayFrom(run);
  if (from === null) return <p className="course-widget__note">Your run has no full checkpoint yet. Check again when its first is saved.</p>;
  return <figure className="course-widget course-update">
    {!data && <Explained action="courses.update.take">
      {control => <button {...control} type="button" className="button button--primary" disabled={asked && result.isPending}
        onClick={() => setAsked(true)}>Take one real update</button>}
    </Explained>}
    {asked && result.isPending && <Loading label="Taking one update of your run on this computer" />}
    {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
    {data && <div className="course-update__part">
      <p>The weight with the largest gradient in this update, <span className="course-token">{data.update.parameter}[{data.update.index.join(", ")}]</span>:</p>
      <dl className="course-facts">
        <div><dt>Its value</dt><dd className="num">{figure(data.update.value, 6)}</dd></div>
        <div><dt>Its gradient</dt><dd className="num">{figure(data.update.grad, 4)}</dd></div>
      </dl>
      <p>The gradient is {data.update.grad > 0 ? "positive: raising this weight a little would raise this batch's loss" : data.update.grad < 0 ? "negative: raising this weight a little would lower this batch's loss" : "0: a small change to this weight would not move this batch's loss"}.</p>
    </div>}
    <figcaption>{from < run.step
      ? `Your run's update ${from + 1}, taken again now on a copy in memory from its checkpoint at update ${from}; your run is not changed.`
      : `An update after your run's last, taken now on a copy in memory from its checkpoint at update ${from}; your run is not changed.`}</figcaption>
  </figure>;
}
