/**
 * Live events from the server (`GET /api/events`): training steps, evaluations,
 * checkpoints, run status changes and tokeniser progress.
 *
 * The whole app shares one `EventSource`. It opens when the first component starts
 * listening and closes when the last one stops.
 *
 * The connection can drop: the server restarts, or it is not up yet when the page
 * loads. The browser retries a dropped stream by itself, but gives up for good if
 * the server answers with an error (as Vite's proxy does while the server is down),
 * so then this module opens a new one after a pause that grows from 1 s to 10 s.
 * Whatever was published while the stream was down is lost, so each time it opens
 * again after a drop, every listener's `onResync` is called to refetch what it shows.
 */

import { api } from "./client";
import { readOnlyRunsQuery } from "./queries";
import type { QueryKey } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useSyncExternalStore } from "react";
import type { LabEvent } from "./types";
import { reloadAfterReset } from "./resetNavigation";

export type LiveEventHandler = (event: LabEvent) => void;

/** "connecting" before the stream has first opened, "open", or "reconnecting" after it dropped. */
export type LiveConnection = "connecting" | "open" | "reconnecting";

interface Listener {
  event: LiveEventHandler;
  resync: () => void;
}

const EVENTS_PATH = "/api/events";
/** `EventSource.CLOSED`: the browser has given up on this stream. */
const CLOSED = 2;
export const FIRST_RETRY_MS = 1000;
export const MAX_RETRY_MS = 10_000;

const listeners = new Set<Listener>();
const connectionListeners = new Set<() => void>();
let source: EventSource | null = null;
let connection: LiveConnection = "connecting";
/** True after a drop, until the stream opens again and listeners have resynced. */
let missedEvents = false;
let retryMs = FIRST_RETRY_MS;
let retryTimer: ReturnType<typeof setTimeout> | null = null;

function setConnection(next: LiveConnection): void {
  if (connection === next) return;
  connection = next;
  for (const notify of [...connectionListeners]) notify();
}

/** Call `call` for every listener; one that throws does not stop the others. */
function each(call: (listener: Listener) => void): void {
  // A copy, so a listener that stops listening does not disturb the loop.
  for (const listener of [...listeners]) {
    try {
      call(listener);
    } catch (error) {
      console.error("A live event listener failed:", error);
    }
  }
}

function open(): void {
  const opened = new EventSource(EVENTS_PATH);
  source = opened;
  opened.onopen = () => {
    retryMs = FIRST_RETRY_MS;
    setConnection("open");
    if (missedEvents) {
      missedEvents = false;
      each((listener) => listener.resync());
    }
  };
  opened.onerror = () => {
    missedEvents = true;
    setConnection("reconnecting");
    if (opened.readyState !== CLOSED) return; // the browser is retrying by itself
    opened.close();
    source = null;
    // EventSource hides the HTTP status. A JSON request tells the layout if the
    // restarted server now needs a token; an ordinary outage keeps retrying.
    void api.get("/api/system").catch(() => undefined);
    retryTimer = setTimeout(() => {
      retryTimer = null;
      if (listeners.size > 0) open();
    }, retryMs);
    retryMs = Math.min(retryMs * 2, MAX_RETRY_MS);
  };
  opened.onmessage = (message: MessageEvent<string>) => {
    let event: LabEvent;
    try {
      event = JSON.parse(message.data) as LabEvent;
    } catch {
      return; // not an event this app can read
    }
    if (event.type === "lab.reset") {
      reloadAfterReset();
      return;
    }
    each((listener) => listener.event(event));
  };
}

function close(): void {
  if (retryTimer !== null) clearTimeout(retryTimer);
  retryTimer = null;
  source?.close();
  source = null;
  missedEvents = false;
  retryMs = FIRST_RETRY_MS;
  setConnection("connecting");
}

function subscribe(listener: Listener): () => void {
  listeners.add(listener);
  if (source === null && retryTimer === null) open();
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) close();
  };
}

export interface LiveEventOptions {
  /** Called when the stream opens again after a drop: events may have been missed. */
  onResync?: () => void;
}

/**
 * Call `handler` with every live event while the component is mounted. The latest
 * `handler` and `onResync` are always the ones called, so they may close over
 * current state.
 */
export function useLiveEvents(handler: LiveEventHandler, options: LiveEventOptions = {}): void {
  const latest = useRef({ handler, onResync: options.onResync });
  useLayoutEffect(() => {
    latest.current = { handler, onResync: options.onResync };
  });
  useEffect(
    () =>
      subscribe({
        event: (event) => latest.current.handler(event),
        resync: () => latest.current.onResync?.(),
      }),
    [],
  );
}

/** The state of the shared stream, for showing that live updates have stopped. */
export function useLiveConnection(): LiveConnection {
  return useSyncExternalStore(
    (notify) => {
      connectionListeners.add(notify);
      return () => connectionListeners.delete(notify);
    },
    () => connection,
  );
}

/** Events that report progress without changing a stored run or tokeniser. */
const PROGRESS_EVENTS = new Set<string>(["run.step", "run.eval", "run.hardware", "run.phases", "tokeniser.progress"]);

/** Which queries to refetch: every query whose key starts with `queryKey`, or only that key with `exact`. */
export interface RefreshFilter {
  queryKey: QueryKey;
  exact?: boolean;
}

/**
 * The queries an event makes stale; none if it changes nothing the server stores
 * about the run or tokeniser itself.
 *
 * Query keys start with the feature name, so `["runs"]` covers the run list, each run
 * and its metrics. Progress rows (`run.step`, `run.eval`, `run.hardware`, `tokeniser.progress`)
 * arrive many times a second while training; refetching on each would re-download
 * every metric each time. Screens that show them append them from their own
 * `useLiveEvents` handler instead, and the layout patches what they carry into the
 * run list. A change of status refreshes everything about runs. A checkpoint
 * changes the run's saved-step lists, including the authored lesson's bounded
 * catalogue. Refresh those, not pinned lesson steps or metrics (megabytes for a
 * long run). Metrics are kept live by the rows. Comparison publication must emit
 * run.status after the durable record changes, even if the status value is unchanged.
 */
export function queriesToRefresh(event: LabEvent): RefreshFilter[] {
  const type: string = event.type;
  if (PROGRESS_EVENTS.has(type)) return [];

  if (event.type === "dataset.ready" || event.type === "dataset.failed") {
    return [{ queryKey: ["datasets"], exact: true }, { queryKey: ["datasets", event.dataset_id], exact: true }];
  }
  if (event.type === "run.embedding_eval") return [{ queryKey: ["runs", event.run_id, "metrics"], exact: true }];
  if (event.type === "run.checkpoint" || (event.type === "storage.progress" && event.status !== "running")) {
    return [
      { queryKey: ["runs"], exact: true },
      { queryKey: readOnlyRunsQuery.queryKey, exact: true },
      { queryKey: ["runs", event.run_id], exact: true },
      // The authored Qwen lesson has a separate bounded saved-step catalogue.
      // Do not refresh heavy metrics or silently reopen its pinned step evidence.
      ...(event.type === "run.checkpoint"
        ? [{ queryKey: ["runs", event.run_id, "chat-tuning"], exact: true }]
        : []),
    ];
  }
  if (type.startsWith("run.")) return [{ queryKey: ["runs"] }];
  if (type.startsWith("tokeniser.")) return [{ queryKey: ["tokenisers"] }];
  return [];
}
