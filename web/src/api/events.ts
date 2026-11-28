/**
 * Live events from the server (`GET /api/events`): training steps, evaluations,
 * checkpoints, run status changes and tokeniser progress.
 *
 * The whole app shares one `EventSource`. It opens when the first component starts
 * listening and closes when the last one stops; the browser reconnects it by itself
 * if the server restarts.
 */

import type { QueryKey } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef } from "react";
import type { LabEvent } from "./types";

export type LiveEventHandler = (event: LabEvent) => void;

const EVENTS_PATH = "/api/events";

const handlers = new Set<LiveEventHandler>();
let source: EventSource | null = null;

function open(): void {
  source = new EventSource(EVENTS_PATH);
  source.onmessage = (message: MessageEvent<string>) => {
    let event: LabEvent;
    try {
      event = JSON.parse(message.data) as LabEvent;
    } catch {
      return; // not an event this app can read
    }
    // A copy, so a handler that stops listening does not disturb the loop.
    for (const handler of [...handlers]) handler(event);
  };
}

function subscribe(handler: LiveEventHandler): () => void {
  handlers.add(handler);
  if (source === null) open();
  return () => {
    handlers.delete(handler);
    if (handlers.size === 0 && source !== null) {
      source.close();
      source = null;
    }
  };
}

/**
 * Call `handler` with every live event while the component is mounted. The latest
 * `handler` is always the one called, so it may close over current state.
 */
export function useLiveEvents(handler: LiveEventHandler): void {
  const latest = useRef(handler);
  useLayoutEffect(() => {
    latest.current = handler;
  });
  useEffect(() => subscribe((event) => latest.current(event)), []);
}

/** Events that report progress without changing a stored run or tokeniser. */
const PROGRESS_EVENTS = new Set<string>(["run.step", "run.eval", "tokeniser.progress"]);

/**
 * The query key prefix an event makes stale, or null if it changes nothing the server
 * stores about the run or tokeniser itself.
 *
 * Query keys start with the feature name, so `["runs"]` covers the run list, each run
 * and its metrics. Progress rows (`run.step`, `run.eval`, `tokeniser.progress`)
 * arrive many times a second while training; refetching on each would re-download
 * every metric each time. Screens that show them append them from their own
 * `useLiveEvents` handler instead, and the step they carry is patched into the run
 * list by the layout. Status changes and checkpoints do change what is stored, and
 * make the feature's queries refetch.
 */
export function queryKeyToRefresh(event: LabEvent): QueryKey | null {
  const type: string = event.type;
  if (PROGRESS_EVENTS.has(type)) return null;
  if (type.startsWith("run.")) return ["runs"];
  if (type.startsWith("tokeniser.")) return ["tokenisers"];
  return null;
}

