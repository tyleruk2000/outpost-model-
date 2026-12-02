import { createContext, useContext } from "react";
import type { SavedModelFormat } from "../../api/types";

/** A verified saved model and its explicit format when that format was pinned. */
export type MicroscopeSelection = Readonly<{
  runId: string;
  step: number;
  revision: string;
  format?: SavedModelFormat;
  confirmPrivate: boolean;
}>;

/** A comparison is verified independently. Numerical pair requests must verify both revisions together. */
export type MicroscopeSelectionPair = Readonly<{
  primary: MicroscopeSelection;
  comparison?: MicroscopeSelection;
  authorise?: () => boolean;
}>;

/** A recorded selection also checks its browser receipt at asynchronous boundaries. */
export function canReadSavedEvidence(authorise?: () => boolean, signal?: AbortSignal) {
  return !signal?.aborted && (authorise?.() ?? true);
}

/** Keep future prompt, token and position state beneath the provider, keyed by its exact selection. */
export const MicroscopeSelectionContext = createContext<MicroscopeSelectionPair | null>(null);

export function useMicroscopeSelection(): MicroscopeSelectionPair | null {
  return useContext(MicroscopeSelectionContext);
}
