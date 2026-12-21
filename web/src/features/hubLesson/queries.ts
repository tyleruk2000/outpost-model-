/**
 * The Hub lesson's reads and actions. Opening any step reads only `GET /api/hub-lesson`,
 * which starts nothing and connects to nothing. The three things that connect out are
 * presses: Download CLIPSeg, Fetch the example picture and Check the Hub now.
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { Download, DownloadLists } from "../../api/types";
import type { DownloadsStarted, FilesState, HubCheck, HubLessonStatus, ModelCard } from "./types";

const root = "/api/hub-lesson";
export const statusKey = ["hub-lesson", "status"] as const;
const downloadsKey = ["downloads", "list"] as const;

/** Downloads tags each of this lesson's files with `{kind: "hub-lesson", key: <file name>}` (plan task 2). */
function lessonKey(download: Download): string | null {
  const purpose = download.purpose as { kind?: unknown; key?: unknown } | null;
  return purpose?.kind === "hub-lesson" && typeof purpose.key === "string" ? purpose.key : null;
}

/** Whether a Downloads event is about one of this lesson's files. */
function aboutLesson(event: { type: string; download?: Download }): boolean {
  return (event.type === "download.updated" && event.download !== undefined && lessonKey(event.download) !== null)
    || event.type === "download.removed";
}

/** The lesson's status: recorded facts and what is on this computer. Kept current while its files download. */
export function useHubLesson() {
  const client = useQueryClient();
  useLiveEvents((event) => {
    if (aboutLesson(event as { type: string; download?: Download })) {
      void client.invalidateQueries({ queryKey: statusKey });
    }
  }, { onResync: () => void client.invalidateQueries({ queryKey: statusKey }) });
  return useQuery({ queryKey: statusKey, queryFn: ({ signal }) => api.get<HubLessonStatus>(root, { signal }) });
}

export interface LessonTransfer {
  /** The files' bytes received so far, and in all, from Downloads. */
  received: number;
  total: number;
  /** The first file Downloads needs attention for, with its error. */
  attention: Download | null;
}

/**
 * This lesson's entries in Downloads (only while some are downloading or failed, so an
 * ordinary visit reads nothing more): the bytes received for progress, and the error of
 * a file that failed. `names` are the file names of one kind (the model's, or the picture's).
 */
export function useLessonTransfer(state: FilesState | undefined, belongs: (key: string) => boolean): LessonTransfer | null {
  const client = useQueryClient();
  const enabled = state === "downloading" || state === "failed";
  useLiveEvents((event) => {
    if (!enabled || event.type !== "download.updated" || lessonKey(event.download) === null) return;
    const list = client.getQueryData<DownloadLists>(downloadsKey);
    if (!list) return;
    const replace = (items: Download[]) => items.map((item) => item.id === event.download_id ? event.download : item);
    const known = [...list.in_progress, ...list.needs_attention].some((item) => item.id === event.download_id);
    if (known) client.setQueryData<DownloadLists>(downloadsKey, { ...list, in_progress: replace(list.in_progress), needs_attention: replace(list.needs_attention) });
    else void client.invalidateQueries({ queryKey: downloadsKey });
  });
  const lists = useQuery({
    queryKey: downloadsKey,
    queryFn: ({ signal }) => api.get<DownloadLists>("/api/downloads", { signal }),
    enabled,
  });
  if (!enabled || !lists.data) return null;
  const mine = (items: Download[]) => items.filter((item) => {
    const key = lessonKey(item);
    return key !== null && belongs(key);
  });
  const moving = mine(lists.data.in_progress);
  const attention = mine(lists.data.needs_attention);
  const all = [...moving, ...attention];
  return {
    received: all.reduce((sum, item) => sum + item.received_bytes, 0),
    total: all.reduce((sum, item) => sum + (item.total_bytes ?? 0), 0),
    attention: attention[0] ?? null,
  };
}

/** Start one of the lesson's pinned downloads: the model's 8 files, or the example picture. */
export function useStartDownload(what: "download" | "picture") {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => startDownload(what),
    onSettled: () => client.invalidateQueries({ queryKey: statusKey }),
  });
}

/** `POST /api/hub-lesson/download` or `/picture`, acknowledged by the person's press. */
export function startDownload(what: "download" | "picture"): Promise<DownloadsStarted> {
  return api.post<DownloadsStarted>(`${root}/${what}`, { acknowledge: true });
}

/** Ask the Hub for both models' public details now (`POST /api/hub-lesson/check`). */
export function useCheckHub() {
  return useMutation({ mutationFn: () => checkHub() });
}

export function checkHub(): Promise<HubCheck> {
  return api.post<HubCheck>(`${root}/check`, {});
}

/** The downloaded card's own text, read from the lab's copy only once the files are ready. */
export function useModelCard(ready: boolean) {
  return useQuery({
    queryKey: ["hub-lesson", "card"],
    queryFn: ({ signal }) => api.get<ModelCard>(`${root}/card`, { signal }),
    enabled: ready,
  });
}
