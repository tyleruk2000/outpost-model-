import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { activeJob, evidenceId, knowledge, knowledgePath, resultCollection, workQuery } from "./api";
import { stateTitle, wallDuration } from "./Teaching";
import type { JobStatus } from "./types";

const stageNames: Record<string, string> = {
  starting: "Starting", reading: "Reading prepared text", preparing: "Preparing documents",
  scoring_words: "Scoring words", encoding_question: "Encoding the question", running_minilm: "Checking and running local MiniLM", encoding_chunks: "Encoding passages",
  projecting_vectors: "Making the passage map", generating_answers: "Generating answers", saving: "Saving the result", complete: "Saved",
};

export function useWork(id: string) {
  const client = useQueryClient();
  const query = useQuery(workQuery(id));
  const stop = useMutation({
    mutationFn: () => knowledge.stop(id),
    onMutate: () => client.cancelQueries({ queryKey: workQuery(id).queryKey }),
    onSuccess: (next) => client.setQueryData<JobStatus>(workQuery(id).queryKey, current =>
      current && !activeJob(current) ? current : next),
    onError: () => void query.refetch(),
  });
  return { query, stop };
}

export function WorkStatus({ work, showDuration = true }: { work: ReturnType<typeof useWork>; showDuration?: boolean }) {
  const { query, stop } = work;
  const data = query.data;
  const pending = activeJob(data);
  return <div className="kb-stack">
    {query.isPending && <Loading label="Checking the work" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {data && <div className="kb-job">
      <div role="status"><strong>{stateTitle[data.state]}</strong>
        {pending && <> · {stageNames[data.stage] ?? data.stage.replaceAll("_", " ")}
          {data.done !== null && data.total !== null ? ` · ${data.done} of ${data.total}` : ""}</>}
      </div>
      {pending && <progress aria-label="Work progress"
        {...(data.done !== null && data.total !== null && data.total > 0 ? { value: data.done, max: data.total } : {})} />}
      {pending && data.kind === "compare" && <p>Stopping keeps the answers already finished, saved as a cancelled attempt that you can open or delete.</p>}
      {pending && <Explained action="knowledge.work.stop">
        {control => <div><button {...control} className="button button--small" type="button"
          disabled={data.state === "stopping" || stop.isPending} onClick={() => stop.mutate()}>Stop</button></div>}
      </Explained>}
      {showDuration && data.finished_at && <p className="section__note">Job wall time {wallDuration(Date.parse(data.finished_at) - Date.parse(data.started_at))}
        {" · "}{data.kind === "prepare" ? "Document preparation" : data.kind === "search" ? "Question-time retrieval" : "Answer generation"}</p>}
      {data.error && <ErrorState error={new ApiError({ status: 0, ...data.error })} />}
      {data.state === "cancelled" && !data.result_id && <p>The work stopped before saving a result.</p>}
      {data.result_id && <Link to={knowledgePath(resultCollection[data.kind], data.result_id)}>
        {data.kind === "compare" ? "Open saved attempt" : "Open saved result"}</Link>}
    </div>}
    {stop.isError && <ErrorState error={stop.error} />}
  </div>;
}

export function WorkPage({ id }: { id: string }) {
  const work = useWork(id);
  if (!evidenceId(id)) return <Empty title="Unknown work" hint="Choose an active Knowledge job from the task list."
    action={<Link to="/downloads">Open Downloads and tasks</Link>} />;
  return <section className="kb-panel" aria-label="Knowledge-base work">
    <h2>Knowledge-base work</h2>
    <WorkStatus work={work} />
    <Link to="/knowledge">Back to the knowledge-base lab</Link>
  </section>;
}
