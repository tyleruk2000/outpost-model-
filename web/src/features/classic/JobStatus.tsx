import { ErrorState } from "../../components/StateViews";
import type { useClassicJob } from "./api";
import { formatCount } from "../../components/format";

const stages: Record<string, string> = {
  opening_model: "Opening the saved count model", checking: "Checking the source text", opening_train: "Opening the training IDs",
  opening_val: "Opening the held-back IDs", verifying: "Checking the IDs against their fingerprints",
  opening_reference: "Opening the saved GPT step", building_table: "Building the table", logistic: "Fitting logistic regression",
  tree: "Growing decision trees", boosting: "Adding boosting rounds", count_model: "Scoring the count model",
  gpt: "Scoring the GPT", opening_run: "Opening the saved GPT step", clustering: "Grouping the trained rows",
  clustering_step_0: "Grouping the step 0 rows",
};

/** The running job's stage and progress, announced politely, and its failure if it failed. */
export function JobStatus<R>({ job, retry }: { job: ReturnType<typeof useClassicJob<R>>; retry?: (() => void) | undefined }) {
  const s = job.status;
  return <>
    <div role="status" className="classic-status">
      {job.busy && !s && "Waiting for the lab…"}
      {s && s.state === "running" && <>{stages[s.stage] ?? s.stage.replaceAll("_", " ")} · {s.elapsed_seconds.toFixed(1)} s
        {s.total > 0 && <> · {formatCount(s.done)} of {formatCount(s.total)} <progress value={s.done} max={s.total} aria-label={stages[s.stage] ?? s.stage} /></>}</>}
      {s && s.state === "completed" && `Finished in ${s.elapsed_seconds.toFixed(2)} s on this computer.`}
      {s && s.state === "cancelled" && "Stopped. Nothing was kept."}
    </div>
    {job.error != null && <ErrorState error={job.error} retry={retry} />}
  </>;
}
