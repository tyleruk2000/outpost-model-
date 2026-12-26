import type { RunInfo, StorageItem, StorageRest } from "../../api/types";
import { noNames, type RecordNames, runLabel } from "../../components/recordNames";

export type SpaceKind = StorageItem["type"] | StorageRest["type"];

/** One block of the space picture: a run on its own, or every other item of one kind together. */
export interface SpacePart {
  key: string;
  kind: SpaceKind;
  label: string;
  bytes: number;
  /** The part of `bytes` the server records as copied to the archive (a run only). */
  archived: number;
  /** The part of `bytes` that is the chat children's own copies of saves (lab-w70). */
  saveCopies?: number;
}

const groups: Record<Exclude<SpaceKind, "run" | "knowledge" | "outpost_chat" | "agents" | "other">, string> = {
  dataset: "Datasets", tokeniser: "Tokenisers", upload: "Uploads",
};

/**
 * A stored run's label, from its record in the runs list. One it cannot name (the list
 * does not hold it yet, or its record names no dataset) keeps its kind, as the storage
 * list names it: "Embedding run 3e7327".
 */
function storedRunLabel(item: StorageItem, runs: RunInfo[] | undefined, names: RecordNames): string {
  const run = runs?.find((one) => one.id === item.id);
  const kind = item.name.charAt(0).toUpperCase() + item.name.slice(1).replaceAll("_", " ");
  return runLabel({ id: item.id, config: run?.config ?? {}, experiment: run?.experiment ?? null }, names, { unnamed: kind });
}

/**
 * The recorded sizes from `/api/storage`, as shares of their sum: each run on its own,
 * the other kinds added together, and each other entry of the data folder (`rest`), largest
 * first. An item without a size is counted apart. A run is labelled as everywhere else
 * (`recordNames.runLabel`); one it cannot name, by its kind and id.
 */
export function spaceShares(items: StorageItem[], runs: RunInfo[] | undefined, rest: StorageRest[] = [], names: RecordNames = noNames) {
  const parts: SpacePart[] = [];
  const grouped = new Map<string, { kind: SpaceKind; bytes: number; count: number }>();
  let unmeasured = 0;
  for (const item of items) {
    if (item.bytes === null) { unmeasured += 1; continue; }
    if (item.type === "run") {
      parts.push({ key: "run:" + item.id, kind: "run", label: storedRunLabel(item, runs, names),
        bytes: item.bytes, archived: Math.min(item.archived_bytes ?? 0, item.bytes) });
    } else if (item.type === "knowledge" || item.type === "outpost_chat" || item.type === "agents") {
      parts.push({ key: item.type, kind: item.type, label: item.name, bytes: item.bytes, archived: 0 });
    } else {
      const group = grouped.get(item.type) ?? { kind: item.type, bytes: 0, count: 0 };
      grouped.set(item.type, { ...group, bytes: group.bytes + item.bytes, count: group.count + 1 });
    }
  }
  for (const row of rest) {
    parts.push({ key: "rest:" + row.id, kind: "other", label: row.name, bytes: row.bytes, archived: 0,
      ...(row.save_copies_bytes ? { saveCopies: row.save_copies_bytes } : {}) });
  }
  for (const [type, group] of grouped) {
    parts.push({ key: type, kind: group.kind, label: `${groups[type as keyof typeof groups]} (${group.count})`, bytes: group.bytes, archived: 0 });
  }
  parts.sort((a, b) => b.bytes - a.bytes);
  const total = parts.reduce((sum, part) => sum + part.bytes, 0);
  const runBytes = parts.filter((part) => part.kind === "run").reduce((sum, part) => sum + part.bytes, 0);
  return { parts, total, runBytes, unmeasured };
}

/** A share as a whole percentage; "under 1%" rather than a misleading 0% for a small non-zero part. */
export function formatShare(bytes: number, total: number): string {
  if (total <= 0 || bytes <= 0) return "0%";
  const share = (bytes / total) * 100;
  return share < 1 ? "under 1%" : `${Math.round(share)}%`;
}
