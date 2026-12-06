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

/** Whether the run started from another model's weights (a fine-tune), not from random ones. */
export const isFineTune = (run: RunInfo) => run.config.native_fine_tuning != null;

/** The run the training lessons read: the newest trained from scratch, else the newest. */
export const trainingRun = (lab: CourseLab) => lab.scratchRun ?? lab.run;

/** The computed answers read from a run's losses, with where each came from. */
export async function lossAnswer(compute: { kind: string }, lab: CourseLab, run: RunInfo, signal?: AbortSignal): Promise<{ value: number; source: string }> {
  const source = `your newest run trained from scratch (${run.step.toLocaleString("en-GB")} updates)`;
  const losses = await runLosses(run, signal);
  const last = losses.evals.at(-1);
  if (!last) throw new Error("Your run has no evaluation yet: wait for its first loss check.");
  if (compute.kind === "val-train-gap") return { value: last.val_loss - last.train_loss, source: `${source}, its evaluation at update ${last.step.toLocaleString("en-GB")}` };
  if (compute.kind === "chance-from-val") return { value: Math.exp(-last.val_loss), source: `${source}, its validation loss ${last.val_loss.toFixed(3)} at update ${last.step.toLocaleString("en-GB")}` };
  const lnV = Math.log(await runVocab(lab, run, signal));
  return { value: lnV - last.val_loss, source: `${source}: ln V is ${lnV.toFixed(3)} and its validation loss at update ${last.step.toLocaleString("en-GB")} was ${last.val_loss.toFixed(3)}` };
}
