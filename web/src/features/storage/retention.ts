/**
 * The saved-file limit's server shapes and the words the screen uses for them.
 *
 * Written from `server/modellab/training/retention/preview.py` (`Preview`, `Entry`),
 * `training/retention/preview_routes.py` (`Proposal`, `Applied`, `Check`, `Settled`) and the
 * planner's protection reasons in `training/retention/plan.py` (`plan_retention`).
 */

export type Limit = { version: 1; mode: "limit_bytes"; limit_bytes: number; keep_initial: boolean; keep_final: boolean };
export type KeepAll = { version: 1; mode: "keep_all" };
export type Policy = Limit | KeepAll;
export type Totals = { measured_bytes: number; recorded_bytes: number; recorded_files: number; unknown_files: number; exact_bytes: number | null };
export type SavedFile = {
  format: "checkpoint" | "snapshot";
  step: number;
  bytes: number | null;
  byte_source: "measured" | "recorded" | "unknown";
  eligible: boolean;
  protected: string[];
  would_remove: boolean;
};
export type Preview = {
  placement: "settled" | "offline" | "archived" | "moving" | "unresolved";
  supports_policy: boolean;
  policy_status: "keep_all_default" | "recorded" | "suspended";
  recorded_policy: Policy | null;
  preview_policy: Policy;
  continuation?: "unverified" | "verified";
  interrupted_removal?: "snapshot" | "checkpoint" | null;
  /** Saves whose ownership record was left unfinished when the lab stopped mid-save. */
  unfinished_records?: { format: SavedFile["format"]; step: number }[];
  enrolled?: boolean;
  entries: SavedFile[];
  totals: { held: Totals; retained: Totals; removable: Totals };
  protected_excess_bytes: number | null;
  estimate: { initial_bytes: number; checkpoint_bytes: number; snapshot_bytes: number } | null;
};
export type Proposal = { preview: Preview; token: string; expires_in_seconds: number };
export type Applied = {
  policy: Policy;
  removed: { format: SavedFile["format"]; step: number; bytes: number }[];
  removed_bytes: number;
  not_removed: { format: SavedFile["format"]; step: number }[];
  stopped: { code: string; message: string; hint: string | null } | null;
};
export type Checked = { check: string; step: number; expires_in_seconds: number };
export type Settled = { settled: boolean; restored: boolean };
/** `POST .../retention/finish-records`: the records finished and those left as they were. */
export type FinishedRecords = { finished: { format: SavedFile["format"]; step: number }[]; left: { format: SavedFile["format"]; step: number }[] };

/** The exact command the owner runs once, by hand, with the lab stopped (the plan's D2). */
export const ENROL_COMMAND =
  "cd server && uv run python -c \"from pathlib import Path; from modellab.retention_admission import enrol; enrol(Path('../data').resolve())\"";

const numbers = new Intl.NumberFormat("en-GB");
export const count = (value: number) => numbers.format(value);
export const size = (value: number) => Number.isSafeInteger(value)
  ? `${numbers.format(value)} ${value === 1 ? "byte" : "bytes"}` : "Size exceeds this view’s precision";

export const kindName = (format: SavedFile["format"]) => format === "checkpoint" ? "Full checkpoint" : "Snapshot";
export const fileName = (file: { format: SavedFile["format"]; step: number }) => `${kindName(file.format)} at step ${count(file.step)}`;

/** Every reason the planner can give for keeping a file, in plain words. */
export const protectionText: Record<string, string> = {
  // The guide's words (docs/saved-file-limits.md, "Interrupted removals"): a file put back after an
  // interrupted removal is listed this way and stays kept.
  unregistered: "The lab has no record that it wrote this exact file, so it is kept for good and no limit removes it. "
    + "A file put back after an interrupted removal is listed this way: moving it back changed its change time, "
    + "so the lab can no longer prove the bytes are the ones it saved. You can still delete the run",
  unknown_owner: "Who wrote this file is unknown",
  offline: "Its storage location is disconnected",
  unresolved: "The file differs from the lab’s record",
  unverifiable: "The file could not be checked",
  // Set on every file when this run cannot have a limit here: the data folder is not enrolled,
  // the run is a lesson, a Tiny laboratory run or another kind, or its storage is not settled
  // (`training/retention/preview.py` `_as_preview`).
  unsupported: "No limit can apply to this run here, so every file is kept",
  placement_unsettled: "The run’s storage is being moved, or is archived",
  inventory_unmeasured: "Not every file could be measured, so nothing is removed",
  publication_unsettled: "The newest save could not be confirmed as written by the lab, readable and measured, so every file is kept",
  published: "The newest save",
  latest_full: "The newest full checkpoint: training continues from it",
  usable_full: "Checked: training can carry on from it",
  continuation_unverified: "A full checkpoint is kept until “Check continued training” has passed for the newest one",
  initial: "The starting save, which is always kept",
  final: "The finished run’s final checkpoint (Keep the final full checkpoint is on)",
  operation: "Open in the lab right now",
  browser: "Protected by a browser tab",
};
export const reasonText = (reason: string) => protectionText[reason] ?? "Kept for a reason this screen cannot name";
const finishedText = "The run is finished, so every full checkpoint is kept";

/**
 * Why a file the planner did not protect is still kept: under a limit, it fits in what the limit
 * leaves; under Keep all, nothing is removed. Keep all is previewed when no limit is recorded, when the
 * recorded policy cannot be read, and while a recorded limit is being turned off, so the reason names none of them.
 */
export function decision(file: SavedFile, policy?: Policy, finished = false): { word: "Remove" | "Keep"; why: string } {
  if (file.would_remove) return { word: "Remove", why: "Does not fit in what the limit leaves after the kept files" };
  // "unsupported" alone keeps every file; the reasons that follow from it would only repeat it.
  if (file.protected.includes("unsupported")) return { word: "Keep", why: reasonText("unsupported") };
  // A finished run can never take the continued-training check (the server refuses it,
  // `retention_run_finished`), so its full checkpoints are kept for that reason, not "until the check passes".
  const reason = (name: string) => finished && name === "continuation_unverified" ? finishedText : reasonText(name);
  if (file.protected.length) return { word: "Keep", why: file.protected.map(reason).join(". ") };
  if (policy?.mode === "keep_all") return { word: "Keep", why: "This preview keeps every saved file" };
  return { word: "Keep", why: "Fits within the limit" };
}

/** Removed or kept files in step order, as the confirmation named them (the server lists removals newest first). */
export const stepOrder = <T extends { format: SavedFile["format"]; step: number }>(files: T[]): T[] =>
  [...files].sort((a, b) => a.step - b.step || (a.format === b.format ? 0 : a.format === "checkpoint" ? -1 : 1));

/** Saves in step order, full checkpoints before snapshots at the same step. */
export function inStepOrder(entries: SavedFile[]): SavedFile[] {
  return [...entries].sort((a, b) => a.step - b.step || (a.format === b.format ? 0 : a.format === "checkpoint" ? -1 : 1));
}

export const removals = (preview: Preview) => inStepOrder(preview.entries.filter(file => file.would_remove));
export const sameFiles = (a: SavedFile[], b: SavedFile[]) =>
  a.length === b.length && a.every((file, index) => file.format === b[index]?.format && file.step === b[index]?.step);
