import { useLayoutEffect, useRef, useState } from "react";
import { useLiveConnection, useLiveEvents } from "../../../api/events";
import type { RunStepRow } from "../../../api/types";
import { FLUSH_MS } from "../../runs/metrics";
import { UPDATE_FRESH_MS, UPDATE_WINDOW } from "./evidence";

const EMPTY: RunStepRow[] = [];

/** A short window of advancing live observations, independent of the persisted history. */
export function useRecentUpdates(runId: string, running: boolean): RunStepRow[] {
  const connection = useLiveConnection();
  const [visible, setVisible] = useState<RunStepRow[]>(EMPTY);
  const live = useRef({
    rows: EMPTY,
    received: 0,
    eventRunning: true,
    flush: null as ReturnType<typeof setTimeout> | null,
    expire: null as ReturnType<typeof setTimeout> | null,
  });
  const state = live.current;
  const clear = () => {
    if (state.flush !== null) clearTimeout(state.flush);
    if (state.expire !== null) clearTimeout(state.expire);
    state.flush = state.expire = null;
    state.rows = EMPTY;
  };
  const reset = () => {
    clear();
    setVisible(EMPTY);
  };
  useLayoutEffect(() => {
    state.eventRunning = true;
    reset();
    return clear;
  }, [runId, running]);

  useLiveEvents(event => {
    if (!("run_id" in event) || event.run_id !== runId) return;
    if (event.type === "run.status") {
      state.eventRunning = event.status === "running";
      reset();
      return;
    }
    if (!running || !state.eventRunning || event.type !== "run.step"
        || !Number.isSafeInteger(event.step) || event.step < 1) return;
    const prior = state.rows.at(-1);
    if (prior?.step === event.step) return;
    const now = performance.now();
    if (now - state.received > UPDATE_FRESH_MS || (prior && event.step < prior.step)) reset();
    state.received = now;
    state.rows = [...state.rows.slice(1 - UPDATE_WINDOW), event];
    if (state.expire !== null) clearTimeout(state.expire);
    state.expire = null;
    state.flush ??= setTimeout(() => {
      state.flush = null;
      const left = UPDATE_FRESH_MS - (performance.now() - state.received);
      if (left <= 0) reset();
      else {
        setVisible(state.rows);
        state.expire = setTimeout(reset, left);
      }
    }, FLUSH_MS);
  }, { onResync: reset });

  return running && connection === "open" ? visible : EMPTY;
}
