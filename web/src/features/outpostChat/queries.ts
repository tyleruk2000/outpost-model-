import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { CaseSet, ContextView, Overview, Run } from "./types";

export const root = "/api/outpost-chat";

export function useContextView(sid: string, eid: string) {
  return useQuery({ networkMode: "always", retry: false, queryKey: ["outpostChat", "context", sid, eid],
    queryFn: ({ signal }) => api.get<ContextView>(`${root}/context/${encodeURIComponent(sid)}/${encodeURIComponent(eid)}`, { signal }) });
}

export function useOverview() {
  return useQuery({ networkMode: "always", queryKey: ["outpostChat", "overview"],
    queryFn: ({ signal }) => api.get<Overview>(root, { signal }),
    refetchInterval: ({ state }) => state.data?.active && ["running", "stopping"].includes(state.data.active.state) ? 1000 : false });
}

export function useCaseSet(id: string) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!id, queryKey: ["outpostChat", "set", id],
    queryFn: ({ signal }) => api.get<CaseSet>(`${root}/sets/${encodeURIComponent(id)}`, { signal }) });
}

export function useRun(id: string) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!id, queryKey: ["outpostChat", "run", id],
    queryFn: ({ signal }) => api.get<Run>(`${root}/runs/${encodeURIComponent(id)}`, { signal }),
    refetchInterval: ({ state }) => state.data?.state === "running" ? 1000 : false });
}

export const evidencePath = (runId: string, index: number, kind: "request" | "response") =>
  `${root}/runs/${encodeURIComponent(runId)}/evidence/${index}/${kind}`;
