import { createContext, useContext } from "react";

/** Pass all four fields when asking for evidence from a verified saved model. */
export type MicroscopeSelection = Readonly<{
  runId: string;
  step: number;
  revision: string;
  confirmPrivate: boolean;
}>;

/** A comparison is verified independently. Numerical pair requests must verify both revisions together. */
export type MicroscopeSelectionPair = Readonly<{
  primary: MicroscopeSelection;
  comparison?: MicroscopeSelection;
}>;

/** Keep future prompt, token and position state beneath the provider, keyed by its exact selection. */
export const MicroscopeSelectionContext = createContext<MicroscopeSelectionPair | null>(null);

export function useMicroscopeSelection(): MicroscopeSelectionPair | null {
  return useContext(MicroscopeSelectionContext);
}
