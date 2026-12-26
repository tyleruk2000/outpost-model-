/** A run's status as a word, with a dot in its colour. */

import { RUN_STATUS_LABELS } from "../../api/runQueries";

export function RunStatusWord({ status }: { status: string }) {
  return <span className={`status status--run-${status}`}>{RUN_STATUS_LABELS[status] ?? status}</span>;
}
