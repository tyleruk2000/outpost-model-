/** Only local reads. The plan and task board contain estimates calculated on the
 * server. Sample those at a modest rate; transfer progress itself arrives by event. */
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { BackgroundTask, DownloadLists, DownloadPlan, DownloadSettings, LabEvent } from "../../api/types";

const listKey = ["downloads", "list"] as const;
export const planKey = ["downloads", "plan"] as const;
export const settingsKey = ["downloads", "settings"] as const;
const tasksKey = ["tasks"] as const;

export function useDownloadsOverview() {
  const client = useQueryClient();
  const lists = useQuery({
    queryKey: listKey,
    queryFn: ({ signal }) => api.get<DownloadLists>("/api/downloads", { signal }),
  });
  useLiveEvents((event) => {
    if (event.type === "downloads.settings") {
      client.setQueryData(settingsKey, event.settings);
      void client.invalidateQueries({ queryKey: planKey });
    }
    if (event.type === "download.updated") {
      // The list's order, history count and grouping come from the server. A
      // progress reading within the same state just replaces the transfer itself.
      const list = client.getQueryData<DownloadLists>(listKey);
      const previous = list?.in_progress.find((item) => item.id === event.download_id);
      if (list && previous && previous.state === event.download.state) {
        client.setQueryData<DownloadLists>(listKey, {
          ...list, in_progress: list.in_progress.map((item) => item.id === event.download_id ? event.download : item),
        });
        return;
      }
    }
    if (event.type === "download.updated" || event.type === "download.removed") {
      void client.invalidateQueries({ queryKey: ["downloads"], predicate: (query) => query.queryKey[1] !== "settings" });
      void client.invalidateQueries({ queryKey: tasksKey });
    }
  }, { onResync: () => void client.invalidateQueries({ queryKey: ["downloads"] }) });
  return lists;
}

export function usePlan() {
  return useQuery({
    queryKey: planKey,
    queryFn: ({ signal }) => api.get<DownloadPlan>("/api/downloads/plan", { signal }),
    refetchInterval: ({ state }) => state.data?.counts.active || state.data?.counts.waiting ? 5000 : false,
  });
}

export function useSettings() {
  return useQuery({ queryKey: settingsKey, queryFn: ({ signal }) => api.get<DownloadSettings>("/api/downloads/settings", { signal }) });
}

/** Identify a board row using the same subject and units as TaskBoard.listen. */
function taskProgress(event: LabEvent) {
  switch (event.type) {
    case "run.step":
      return { id: `training:${event.run_id}`, stage: "train", unit: "steps", done: event.step };
    case "encoding.progress":
      return {
        id: `encoding:${event.dataset_id}/${event.tokeniser_id}/${event.split}`, stage: "encode",
        unit: "characters", done: event.done, total: event.total,
      };
    case "tokeniser.progress":
      return { id: `tokeniser_training:${event.tokeniser_id}`, stage: "merges", unit: "merges", done: event.done, total: event.total };
    case "neurons.progress":
      return { id: `neuron_index:${event.run_id}/${event.step}`, stage: event.phase, unit: "windows", done: event.done, total: event.total };
    case "dataset.progress": {
      const kind = event.stage === "convert" ? "dataset_conversion" : "dataset_build";
      const units: Record<string, string> = { download: "bytes", read: "files", decode: "rows", rows: "rows", convert: "documents" };
      return {
        id: `${kind}:${event.dataset_id}`, stage: event.stage, unit: units[event.stage] ?? null, label: event.label,
        done: event.done, total: event.total,
      };
    }
  }
}

/** Terminal events and changes to the training queue can change which rows exist. */
const boardChanges = new Set([
  "recorder.operation",
  "run.status", "dataset.ready", "dataset.failed", "dataset.converted", "dataset.conversion_failed",
  "tokeniser.ready", "tokeniser.failed", "neurons.ready", "neurons.failed", "neurons.stopped",
]);

export function useTasks() {
  const client = useQueryClient();
  const tasks = useQuery({
    queryKey: tasksKey,
    queryFn: ({ signal }) => api.get<{ tasks: BackgroundTask[] }>("/api/tasks", { signal }),

  });
  const hasTasks = !!tasks.data?.tasks.length;
  const discoveryReadAt = useRef(-Infinity);
  useEffect(() => {
    // New tasks may have no start event, and rate/ETA exist only on the board.
    // A timer independent of cache writes still fires during rapid training steps.
    const timer = window.setInterval(() => {
      if (document.visibilityState !== "hidden") void client.refetchQueries({ queryKey: tasksKey }, { cancelRefetch: false });
    }, hasTasks ? 3000 : 10000);
    return () => window.clearInterval(timer);
  }, [client, hasTasks]);
  const refresh = () => void client.invalidateQueries({ queryKey: tasksKey });
  useLiveEvents((event) => {
    if (boardChanges.has(event.type)) {
      refresh();
      return;
    }
    const progress = taskProgress(event);
    if (!progress) return;
    const board = client.getQueryData<{ tasks: BackgroundTask[] }>(tasksKey);
    const known = board?.tasks.find((task) => task.id === progress.id);
    if (!board || !known || known.state === "queued") {
      // The first progress event can be the first news of a new task. Its
      // register can disappear before the last event arrives.
      const now = Date.now();
      if (now - discoveryReadAt.current >= 1000) {
        discoveryReadAt.current = now;
        void client.refetchQueries({ queryKey: tasksKey }, { cancelRefetch: false });
      }
      return;
    }
    const sameStage = progress.stage === known.stage;
    client.setQueryData(tasksKey, { tasks: board.tasks.map((task) => task.id !== progress.id ? task : {
      ...task, ...progress,
      total: progress.total === undefined ? known.total : progress.total,
      // The board supplies the latest measured rate and time. After a change of
      // stage they belong to the old unit and must wait for the next board read.
      rate_per_second: sameStage ? known.rate_per_second : null,
      eta_seconds: sameStage ? known.eta_seconds : null,
    }) });
  }, { onResync: refresh });
  return tasks;
}
