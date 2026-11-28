/**
 * How far each byte-pair tokeniser has got with training, from `tokeniser.progress`
 * events.
 *
 * Progress events do not refresh queries (they arrive every 16 merges); they are kept
 * here instead, for the whole Tokenisers screen, so the list and a tokeniser's page
 * show the same numbers as the person moves between them. The `tokeniser.ready` and
 * `tokeniser.failed` events refresh the tokeniser itself (the layout does that).
 */

import { createContext, type ReactNode, useContext, useState } from "react";
import { useLiveEvents } from "../../api/events";

export interface Progress {
  /** Merges learned so far. */
  done: number;
  /** Merges to learn in all. */
  total: number;
}

const ProgressContext = createContext<Record<string, Progress>>({});

export function TokeniserProgressProvider({ children }: { children: ReactNode }) {
  const [progress, setProgress] = useState<Record<string, Progress>>({});
  useLiveEvents((event) => {
    if (event.type !== "tokeniser.progress") return;
    setProgress((known) => ({ ...known, [event.tokeniser_id]: { done: event.done, total: event.total } }));
  });
  return <ProgressContext.Provider value={progress}>{children}</ProgressContext.Provider>;
}

/** The latest progress reported for a tokeniser, if any has been since this screen opened. */
export function useTokeniserProgress(id: string): Progress | undefined {
  return useContext(ProgressContext)[id];
}
