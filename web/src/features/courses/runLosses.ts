/**
 * The newest run's recorded losses (`GET /api/runs/{id}/losses`) and its vocabulary size,
 * for the "How a model learns" lessons: what the run measured as it trained, read now.
 */
import { api } from "../../api/client";
import type { RunInfo, RunLosses, TokeniserInfo } from "../../api/types";
import type { CourseLab } from "./labData";

export function runLosses(run: RunInfo, signal?: AbortSignal) {
  return api.get<RunLosses>(`/api/runs/${encodeURIComponent(run.id)}/losses`, { signal });
}

/** The vocabulary size of the run's own tokeniser: the one the lab picked with it, or read from the lab. */
export async function runVocab(lab: CourseLab, run: RunInfo, signal?: AbortSignal): Promise<number> {
  const id = String(run.config.tokeniser_id);
  if (lab.tokeniser?.id === id) return lab.tokeniser.vocab_size;
  return (await api.get<TokeniserInfo>(`/api/tokenisers/${encodeURIComponent(id)}`, { signal })).vocab_size;
}

/** The first evaluation whose validation loss is below ln V, if any. */
export function firstBelow(losses: RunLosses, lnV: number) {
  return losses.evals.find(row => row.val_loss < lnV);
}

/** Whether the run started from another model's weights (a fine-tune), not from random ones. */
export const isFineTune = (run: RunInfo) => run.config.native_fine_tuning != null;
