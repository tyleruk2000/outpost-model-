/** The Train screen's queries: the model kinds and their settings forms, and starting a run. */

import { api } from "../../api/client";
import type { KindInfo, NewRun, RunInfo } from "../../api/types";

type Signal = { signal: AbortSignal };

/** Every kind the lab can train, with its settings form. They do not change while the lab runs. */
export const kindsQuery = {
  queryKey: ["train", "kinds"] as const,
  queryFn: ({ signal }: Signal) => api.get<KindInfo[]>("/api/kinds", { signal }),
  staleTime: Infinity,
};

export function startRun(body: NewRun): Promise<RunInfo> {
  return api.post<RunInfo>("/api/runs", body);
}
