import type { RunInfo, SavedModelFormat } from "../../api/types";
import { isEncoderRun } from "../embeddings/minilmApi";
import type { SavedObservation } from "../microscope/modelState";

export type SaveChoice = Readonly<{ step: number; format: SavedModelFormat }>;
export type ModelArm = Readonly<{ run: RunInfo; observation: SavedObservation }>;

export function savedChoices(run: RunInfo): SaveChoice[] {
  // Keep the ordinary full-first behaviour if both files share a step number.
  const full = new Set(run.checkpoints);
  const snapshots = isEncoderRun(run) ? [] : run.snapshots ?? [];
  return [...new Set([...full, ...snapshots])].sort((a, b) => a - b)
    .map(step => ({ step, format: full.has(step) ? "checkpoint" : "snapshot" }));
}

export function sameSave(a: SaveChoice | undefined, b: SaveChoice | undefined) {
  return a?.step === b?.step && a?.format === b?.format;
}

export function sameVocabulary(first: ModelArm, second: ModelArm) {
  const a = first.observation.manifest.tokeniser;
  const b = second.observation.manifest.tokeniser;
  return a.type === b.type && a.sha256 === b.sha256;
}
