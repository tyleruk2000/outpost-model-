import { createContext, useContext, useLayoutEffect } from "react";
import type { PlaybackReadiness } from "./useSavedPlayback";

export const PlaybackReadinessContext = createContext<((status: PlaybackReadiness) => void) | undefined>(undefined);

/** Report only evidence from the mounted, exact selection to the shared player. */
export function usePlaybackReadiness(status: PlaybackReadiness | undefined) {
  const report = useContext(PlaybackReadinessContext);
  useLayoutEffect(() => { if (status !== undefined) report?.(status); }, [report, status]);
}
