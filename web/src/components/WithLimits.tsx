/**
 * The server's limits (`GET /api/limits`), with the loading and error states every
 * screen needs while it reads them. The fields are drawn only once the limits are known,
 * so none is shown with a guessed range.
 */

import type { ReactNode } from "react";
import { type Limits, useLimits } from "../api/limits";
import { ErrorState, Loading } from "./StateViews";

export function WithLimits({ children }: { children: (limits: Limits) => ReactNode }) {
  const limits = useLimits();
  if (limits.isPending) return <Loading label="Reading the server's limits" />;
  if (limits.isError) return <ErrorState error={limits.error} retry={() => void limits.refetch()} />;
  return <>{children(limits.data)}</>;
}
