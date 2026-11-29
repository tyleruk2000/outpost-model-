/** Hub metadata comes from the lab. Call these reads only in response to a person's action. */
import { api, type RequestOptions } from "../../api/client";
import type { DownloadPlan, HubDatasetSource } from "../../api/types";
import { formatCount } from "../../components/format";

export const hubPath = "/api/hub/datasets";
export const directFetchLimit = 50_000_000;

export interface HubResult {
  id: string;
  description: string;
  downloads: number | null;
  likes: number | null;
  licence: string | null;
  rows: string | null;
  gated: boolean;
  gated_reason: string | null;
  url: string;
}
export interface HubSearch { results: HubResult[]; filtered: number }
export interface HubSplit {
  name: string;
  rows: number | null;
  bytes: number | null;
  parquet_files: number;
  parquet_bytes: number;
  first_file_bytes: number | null;
  largest_file_bytes: number | null;
  cap_bytes: number;
  fetchable: boolean;
  needs_download: boolean;
  needs_confirmation: boolean;
  download_bytes_at_most: number;
  reason: string | null;
}
export interface HubConfig {
  name: string;
  splits: HubSplit[];
  columns: { name: string; type: string; text: boolean }[];
}
export interface HubDetail {
  id: string;
  renamed_from: string | null;
  licence: string | null;
  licence_note: string | null;
  url: string;
  card: string[];
  revision: string | null;
  gated: boolean;
  reason: string | null;
  usable: boolean;
  partial: boolean;
  configs: HubConfig[];
  preview: { config: string; split: string; columns: string[]; rows: Record<string, string>[]; reason: string | null } | null;
}
export interface HubSelection { detail: HubDetail; disk: DownloadPlan["disk"] | null }
export function validColumn(name: string) {
  return name.length > 0 && Array.from(name).length <= 200 && !Array.from(name).some(ch => ch.charCodeAt(0) < 32);
}
export function needsConfirmation(split: HubSplit, textBytes: number) {
  return split.needs_confirmation || textBytes > directFetchLimit;
}

export async function readHubSelection(id: string, config?: string, split?: string, options?: RequestOptions): Promise<HubSelection> {
  const parts = id.split("/");
  if (parts.length > 2 || parts.some(part => !/^[\w.-]{1,96}$/.test(part) || /^\.+$/.test(part))) {
    throw new Error("The Hub returned an invalid dataset id. Choose another result.");
  }
  const query = new URLSearchParams();
  if (config !== undefined) query.set("config", config);
  if (split !== undefined) query.set("split", split);
  const path = hubPath + "/" + parts.map(encodeURIComponent).join("/") + (query.size ? "?" + query : "");
  const detail = await api.get<HubDetail>(path, options);
  if (detail.id !== id && detail.renamed_from !== id) throw new Error("The Hub returned details for another dataset. Open the dataset again.");
  if (detail.usable && (!detail.preview || (config !== undefined && config !== detail.preview.config) ||
    (split !== undefined && split !== detail.preview.split))) {
    throw new Error("The Hub returned details for another selection. Open the configuration and split again.");
  }
  options?.signal?.throwIfAborted();
  if (!detail.usable) return { detail, disk: null };
  // The local download plan is a reading, not a reservation. The build checks each file just before taking it.
  const plan = await api.get<DownloadPlan>("/api/downloads/plan", options);
  return { detail, disk: plan.disk };
}

export function splitProblem(split: HubSplit, disk: HubSelection["disk"]): string | null {
  if (!split.fetchable) return split.reason || "There are no files the lab can fetch in this split.";
  if (disk?.free_after_bytes != null && split.first_file_bytes != null &&
    disk.free_after_bytes - disk.reserve_bytes < split.first_file_bytes) {
    return "There is too little disk space for the first file after planned writes and the minimum reserve.";
  }
  return null;
}

/** Re-open the queued choice when the person presses Make dataset. Only matching, usable details can authorise it. */
export async function validateHubSource(source: HubDatasetSource, options?: RequestOptions): Promise<void> {
  const { detail, disk } = await readHubSelection(source.id, source.config, source.split, options);
  if (detail.id !== source.id || !detail.usable || detail.gated) throw new Error(detail.reason || "The Hub dataset changed. Remove the source and choose it again.");
  const config = detail.configs.find(c => c.name === source.config);
  const split = config?.splits.find(s => s.name === source.split);
  if (!config || !split) throw new Error("The chosen configuration or split is missing. Remove the source and choose it again.");
  const problem = splitProblem(split, disk);
  if (problem) throw new Error(problem);
  if (source.columns.length < 1 || source.columns.length > 20 || new Set(source.columns).size !== source.columns.length ||
    !source.columns.every(name => validColumn(name) && config.columns.some(c => c.text && c.name === name))) {
    throw new Error("A selected column is missing or cannot be read as text. Remove the source and choose its columns again.");
  }
  if (!Number.isSafeInteger(source.max_bytes) || source.max_bytes < 1 || source.max_bytes > split.cap_bytes) {
    throw new Error("The text limit exceeds the current dataset limits. Remove the source and choose it again.");
  }
  if (needsConfirmation(split, source.max_bytes) || source.confirmed_bytes !== undefined) {
    if (source.confirmed_bytes === undefined || !Number.isSafeInteger(source.confirmed_bytes) || source.confirmed_bytes < Math.max(1, split.first_file_bytes ?? split.download_bytes_at_most)) {
      throw new Error("The first file needs a new download confirmation. Remove the source and review the current sizes.");
    }
  }
}
export function count(value: number | null) {
  return value === null ? "unknown" : formatCount(value);
}
