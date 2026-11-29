/**
 * Whether the window is phone-narrow: under 48rem, where the app's frame turns to one
 * column (`app/Layout.css`). Lists that cannot be read as a table at that width show
 * each item stacked instead. False where the browser cannot say (no `matchMedia`).
 */

import { useSyncExternalStore } from "react";

export const NARROW_QUERY = "(max-width: 48rem)";

function subscribe(notify: () => void): () => void {
  if (typeof window.matchMedia !== "function") return () => undefined;
  const list = window.matchMedia(NARROW_QUERY);
  list.addEventListener("change", notify);
  return () => list.removeEventListener("change", notify);
}

function narrowNow(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia(NARROW_QUERY).matches;
}

export function useNarrowScreen(): boolean {
  return useSyncExternalStore(subscribe, narrowNow, () => false);
}
