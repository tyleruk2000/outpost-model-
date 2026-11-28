/** A tokeniser's status in words, with training progress while it trains and the reason if it failed. */

import type { TokeniserInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { useTokeniserProgress } from "./progress";

const STATUS_LABELS: Record<string, string> = { ready: "Ready", training: "Training", failed: "Failed" };

export function TrainingProgress({ id }: { id: string }) {
  const progress = useTokeniserProgress(id);
  if (!progress) return <span className="progress__text">starting…</span>;
  const { done, total } = progress;
  return (
    <span className="progress">
      <span
        className="progress__bar"
        role="progressbar"
        aria-label="Merges learned"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={done}
      >
        <span className="progress__fill" style={{ inlineSize: `${total > 0 ? Math.min(100, (done / total) * 100) : 0}%` }} />
      </span>
      <span className="progress__text">
        {formatCount(done)} of {formatCount(total)} merges
      </span>
    </span>
  );
}

/** The status alone, as a word with a dot in its colour. */
export function StatusWord({ status }: { status: string }) {
  return <span className={`status status--${status}`}>{STATUS_LABELS[status] ?? status}</span>;
}

/** For a list row: the status, then progress or the failure's message. */
export function TokeniserStatus({ tokeniser }: { tokeniser: TokeniserInfo }) {
  return (
    <span className="tokeniser-status">
      <StatusWord status={tokeniser.status} />
      {tokeniser.status === "training" ? <TrainingProgress id={tokeniser.id} /> : null}
      {tokeniser.status === "failed" && tokeniser.error ? <span className="tokeniser-status__error">{tokeniser.error.message}</span> : null}
    </span>
  );
}
