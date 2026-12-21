/**
 * Asking a machine again and again while a page is open and in view, as the design's
 * "Following live, and the rule on connecting out" bounds it, the pattern of
 * `autoCheck.ts`: opening a page and leaving it in view is the person's act, and the
 * page, not the lab, does the asking. Used by a send's steps (`advance` every 2 s) and a
 * copy's following (`progress` every 2 s while the run is unsettled).
 *
 * Bounds:
 * - only while `document.visibilityState` is "visible" and the page is mounted: hiding the
 *   page or leaving it cancels the next request at once (one already on its way finishes);
 * - never two at once: the next is timed from the end of the last, and a press while one
 *   runs is ignored;
 * - after `FAILURES_BEFORE_SLOWING` failures in a row, every `SLOW_EVERY_MS`; one that
 *   works goes back to every `EVERY_MS`;
 * - a step that says there is more (a page of rows was full) asks again at once, at most
 *   `AT_ONCE_IN_A_ROW` times in a row, then waits as usual;
 * - a step that ends in a state only the person can change stops the asking until they
 *   press (`now`).
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { usePageVisible } from "./autoCheck";

export const EVERY_MS = 2_000;
export const SLOW_EVERY_MS = 10_000;
export const FAILURES_BEFORE_SLOWING = 3;
export const AT_ONCE_IN_A_ROW = 20;

/** How one request ended: `more` asks again at once; `stop` waits for the person. */
export type Step = "ok" | "more" | "failed" | "stop";

export function usePageDriven({ step, enabled }: { step: () => Promise<Step>; enabled: boolean }): {
  /** Ask now, because the person pressed (also starts asking again after a stop). Ignored while one runs. */
  now: () => Promise<Step | "skipped">;
  /** Failures in a row. */
  failures: number;
} {
  const visible = usePageVisible();
  const [round, setRound] = useState(0);
  const [failures, setFailures] = useState(0);
  const memory = useRef({ lastAt: null as number | null, failures: 0, stopped: false, again: 0, pending: false, generation: 0, mounted: true });
  const latest = useRef(step);
  latest.current = step;

  useEffect(() => {
    const state = memory.current;
    state.mounted = true;
    return () => { state.mounted = false; };
  }, []);

  const once = useCallback(async (): Promise<Step | "skipped"> => {
    const state = memory.current;
    if (state.pending) return "skipped";
    state.pending = true;
    let outcome: Step;
    try {
      outcome = await latest.current();
    } catch {
      outcome = "failed";
    } finally {
      state.pending = false;
    }
    state.lastAt = Date.now();
    state.failures = outcome === "failed" ? state.failures + 1 : outcome === "stop" ? state.failures : 0;
    state.again = outcome === "more" ? state.again + 1 : 0;
    state.stopped = outcome === "stop";
    if (state.mounted) {
      setFailures(state.failures);
      setRound(value => value + 1);
    }
    return outcome;
  }, []);

  const now = useCallback(() => {
    memory.current.stopped = false;
    return once();
  }, [once]);

  useEffect(() => {
    const state = memory.current;
    state.generation += 1;
    if (!enabled || !visible || state.stopped || state.pending) return;
    const generation = state.generation;
    const every = state.failures >= FAILURES_BEFORE_SLOWING ? SLOW_EVERY_MS : EVERY_MS;
    const atOnce = state.again > 0 && state.again <= AT_ONCE_IN_A_ROW;
    const due = state.lastAt === null || atOnce ? 0 : Math.max(0, state.lastAt + every - Date.now());
    const timer = window.setTimeout(() => {
      // Hidden or left while it waited: not asked.
      if (generation !== state.generation || document.visibilityState !== "visible") return;
      void once();
    }, due);
    return () => {
      window.clearTimeout(timer);
      state.generation += 1;
    };
  }, [enabled, visible, round, once]);

  return { now, failures };
}
