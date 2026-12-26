/** Dataset queries. Every key starts with "datasets", so making one refreshes them all. */

import { api } from "./client";
import type { DatasetInfo, DefaultSource, NewDataset } from "./types";

type Signal = { signal: AbortSignal };

/** Every dataset, newest first. */
export const datasetsQuery = {
  queryKey: ["datasets"] as const,
  queryFn: ({ signal }: Signal) => api.get<DatasetInfo[]>("/api/datasets", { signal }),
};

export function datasetQuery(id: string) {
  return {
    queryKey: ["datasets", id] as const,
    queryFn: ({ signal }: Signal) => api.get<DatasetInfo>(`/api/datasets/${encodeURIComponent(id)}`, { signal }),
  };
}

/** The folder the form suggests (a checkout of Outpost beside this repository) and whether it is there. */
export const defaultSourceQuery = {
  queryKey: ["datasets", "default-source"] as const,
  queryFn: ({ signal }: Signal) => api.get<DefaultSource>("/api/datasets/default-source", { signal }),
};

export function createDataset(body: NewDataset): Promise<DatasetInfo> {
  return api.post<DatasetInfo>("/api/datasets", body);
}

/** How many of a file's characters are held back for validation: the server's `int(len(text) * 0.1)`. */
export function heldBack(chars: number): number {
  return Math.floor(chars * 0.1);
}

export function datasetIsReady(dataset: DatasetInfo): boolean {
  return (dataset.status ?? "ready") === "ready";
}

export function datasetIsUsable(dataset: DatasetInfo): boolean {
  return datasetIsReady(dataset) && dataset.source_availability?.connected !== false;
}

export function datasetStateLabel(dataset: DatasetInfo): string {
  if (datasetIsReady(dataset) && !datasetIsUsable(dataset)) return "Source unavailable";
  return { ready: "Ready", building: "Building", failed: "Failed" }[dataset.status ?? "ready"];
}

/** The `status--*` class for a dataset's state: a ready dataset whose source cannot be reached is not drawn in the ready colour. */
export function datasetStateClass(dataset: DatasetInfo): string {
  if (datasetIsReady(dataset) && !datasetIsUsable(dataset)) return "unavailable";
  return dataset.status ?? "ready";
}

/** A dataset a control lab sent to this lab, named by that control lab. */
export function receivedFrom(received: NonNullable<DatasetInfo["received_from"]>): string {
  return `Received from ${received.controller_name || "a control lab"}`;
}

export function sourceDescription(dataset: DatasetInfo): string {
  if (dataset.received_from) return receivedFrom(dataset.received_from);
  const sources = dataset.sources ?? [];
  if (sources.length > 0) {
    const first = sources[0]!.label;
    return sources.length === 1 ? first : `${first} and ${sources.length - 1} more`;
  }
  return dataset.source_dir ?? "Source not recorded";
}
