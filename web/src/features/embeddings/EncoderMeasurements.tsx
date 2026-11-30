import { ErrorState } from "../../components/StateViews";
import type { Observation } from "./scratchApi";
import { numberReading } from "./scratchApi";

export function ObservationDetails({ observation, step }: { observation: Observation | null; step: number }) {
  return <details className="scratch-inset">
    <summary>Measured retrieval at update {step}</summary>
    {observation?.step !== step ? <p>Checkpoint measurements unavailable at this update.</p> :
      <>
        <p>Success@3 counts questions with a known answer in the first three results. Questions without a known answer stay out of its denominator.</p>
        <ul className="corpus-list scratch-observations" aria-label="Verified checkpoint observations">
          {(["train", "validation"] as const).map(split => {
            const measured = observation.splits[split];
            if (!measured) return null;
            const { numerator, denominator, rate } = measured.success_at_3;
            return <li key={split}>
              <strong>{split === "train" ? "Train" : "Validation"}</strong>
              <span>{measured.examined_queries} questions examined · {measured.judged_pairs} of {measured.candidate_pairs} pairs graded</span>
              <span>Success@3 {rate === null ? `unavailable · ${denominator} known-answer questions`
                : `${numerator} of ${denominator} known-answer questions (${numberReading(rate * 100)}%)`}</span>
            </li>;
          })}
        </ul>
      </>}
  </details>;
}

export function RequestFeedback({ status, error, retry }: { status: string; error?: unknown; retry?: () => void }) {
  if (status === "stale") return <p className="corpus-warning" role="status">Saved evidence changed. Ask again to check these exact weights.</p>;
  if (status === "error") return <ErrorState error={error} retry={retry} />;
  return null;
}

