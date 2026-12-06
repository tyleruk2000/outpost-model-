/**
 * The newest run's losses as it trained, from `GET /api/runs/{id}/losses`: the training
 * loss of every update's batch, the validation loss at every evaluation, and ln V, the
 * loss of a guess that gives every token the same chance. Drawn by the shared `LineChart`.
 */
import { useQuery } from "@tanstack/react-query";
import type { RunInfo } from "../../../api/types";
import { LineChart } from "../../../components/LineChart";
import { ErrorState, Loading } from "../../../components/StateViews";
import type { CourseLab } from "../labData";
import { isFineTune, runLosses, runVocab } from "../runLosses";

export function lossesQuery(lab: CourseLab, run: RunInfo) {
  return {
    queryKey: ["courses", "losses", run.id, run.step] as const,
    queryFn: async ({ signal }: { signal: AbortSignal }) => ({ losses: await runLosses(run, signal), vocab: await runVocab(lab, run, signal) }),
    retry: false,
  };
}

export function Loss({ lab, run }: { lab: CourseLab; run: RunInfo }) {
  const result = useQuery(lossesQuery(lab, run));
  if (result.isPending) return <Loading label="Reading your run's losses" />;
  if (result.isError) return <ErrorState error={result.error} retry={() => void result.refetch()} />;
  const { losses, vocab } = result.data;
  const lnV = Math.log(vocab);
  const series = [
    { name: "Training loss (each update's batch)", points: losses.steps.map(row => ({ x: row.step, y: row.loss })), faint: true },
    { name: "Validation loss (held-back text)", points: losses.evals.map(row => ({ x: row.step, y: row.val_loss })), dots: true },
  ];
  return <figure className="course-widget">
    <LineChart series={series} xLabel="Update" yLabel="Loss" height={200} references={[{ y: lnV, label: "ln V" }]} />
    <figcaption>Your newest run, {run.step.toLocaleString("en-GB")} of {run.total_steps.toLocaleString("en-GB")} updates.
      The faint line is the loss of each update's own batch; the dots are the evaluations on held-back text, every {String(run.config.eval_interval ?? "few")} updates.
      The dashed line is ln V = {lnV.toFixed(3)}, for a vocabulary of {vocab.toLocaleString("en-GB")}.
      {isFineTune(run) ? " This run is a fine-tune: it started from trained weights, so it starts below ln V." : ""}</figcaption>
  </figure>;
}
