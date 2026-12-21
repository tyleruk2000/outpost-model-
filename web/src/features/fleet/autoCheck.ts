/**
 * The Machines screen's own checks, as the design bounds them ("Following live, and the
 * rule on connecting out"): opening the screen checks each machine once, and while the
 * screen stays open and the page visible it checks again every 10 seconds. Opening the
 * screen and leaving it in view is the person's act, as for the run pages and the
 * hardware meter; nothing is asked from a timer of the lab's own, at start-up or while
 * the page is hidden.
 *
 * Bounds, each pinned by `Machines.test.tsx`:
 * - only while `document.visibilityState` is "visible" and the card is on screen: hiding
 *   the page or leaving the screen cancels the next check at once (a check already on
 *   its way finishes; its answer is shown if the card is still there);
 * - never two at once for one machine: the next is timed from the end of the last, and a
 *   press of Check while one runs is ignored, as is a timed one while a press runs;
 * - at most `AUTOMATIC_AT_ONCE` timed checks wait on the lab at once across all cards, so
 *   slow machines neither hold the browser's few connections to the lab nor fill the
 *   lab's eight places for requests to machines;
 * - after `FAILURES_BEFORE_SLOWING` failed checks in a row, one a minute; a check that
 *   reaches the machine goes back to every 10 seconds;
 * - none while the machine's removal preview is open (`MachineCard`): a check rewrites the
 *   record the preview binds, and would make Remove refuse;
 * - none at all for a machine whose identity changed or whose record is unreadable, and
 *   none after a check ends in a state only the person can change (`STOPS`, or the lab's
 *   own refusal) until they press Check.
 */

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";

export const CHECK_EVERY_MS = 10_000;
export const SLOW_CHECK_EVERY_MS = 60_000;
export const FAILURES_BEFORE_SLOWING = 3;
export const AUTOMATIC_AT_ONCE = 2;

/** States no later check can change by itself: the person must remove and add again. */
export const STOPS: ReadonlySet<string> = new Set([
  "fleet_identity_changed", "fleet_key_rejected", "fleet_machine_unknown", "unsafe_fleet_store",
]);

/** How a check ended, for the timing of the next. `skipped`: one was already running. */
export type Outcome = "reachable" | "failed" | "stop" | "skipped";

function subscribe(changed: () => void): () => void {
  document.addEventListener("visibilitychange", changed);
  return () => document.removeEventListener("visibilitychange", changed);
}

/** Whether the page is in view now (`document.visibilityState === "visible"`). */
export function usePageVisible(): boolean {
  return useSyncExternalStore(subscribe, () => document.visibilityState === "visible", () => false);
}

/** Runs at most `size` tasks at once, the rest in the order they came. */
export interface Limiter {
  run(task: () => Promise<unknown>): void;
}

export function createLimiter(size: number): Limiter {
  let running = 0;
  const waiting: (() => Promise<unknown>)[] = [];
  const next = () => {
    while (running < size && waiting.length > 0) {
      const task = waiting.shift()!;
      running += 1;
      void task().catch(() => undefined).finally(() => {
        running -= 1;
        next();
      });
    }
  };
  return { run(task) { waiting.push(task); next(); } };
}

/**
 * Times a card's checks. `check` asks once and says how it ended; `enabled` is false for
 * a machine that must not be asked of the screen's own accord. Returns `afterCheck`,
 * which a press of Check calls with its outcome so the next timed check counts from it
 * (and a press restarts checks that had stopped).
 */
export function useAutomaticChecks({ check, enabled, limiter }: {
  check: () => Promise<Outcome>; enabled: boolean; limiter: Limiter;
}): { afterCheck: (outcome: Outcome) => void } {
  const visible = usePageVisible();
  const [round, setRound] = useState(0);
  const memory = useRef({ lastAt: null as number | null, failures: 0, stopped: false, generation: 0 });
  const latestCheck = useRef(check);
  latestCheck.current = check;

  const afterCheck = useCallback((outcome: Outcome) => {
    const state = memory.current;
    if (outcome === "skipped") return;
    state.lastAt = Date.now();
    state.stopped = outcome === "stop";
    state.failures = outcome === "reachable" ? 0 : outcome === "failed" ? state.failures + 1 : state.failures;
    setRound(value => value + 1);
  }, []);

  useEffect(() => {
    const state = memory.current;
    state.generation += 1;
    if (!enabled || !visible || state.stopped) return;
    const generation = state.generation;
    const every = state.failures >= FAILURES_BEFORE_SLOWING ? SLOW_CHECK_EVERY_MS : CHECK_EVERY_MS;
    const due = state.lastAt === null ? 0 : Math.max(0, state.lastAt + every - Date.now());
    const timer = window.setTimeout(() => {
      limiter.run(async () => {
        // Hidden, left or re-timed while it waited for a place: not asked.
        if (generation !== state.generation || document.visibilityState !== "visible") return;
        const outcome = await latestCheck.current();
        if (outcome === "skipped") return; // a press is running; its end re-times this
        afterCheck(outcome);
      });
    }, due);
    return () => {
      window.clearTimeout(timer);
      state.generation += 1;
    };
  }, [enabled, visible, round, limiter, afterCheck]);

  return { afterCheck };
}
