import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { BodyPreview, ConfirmedResult, Detail, RecorderStatus } from "./types";

export const root = "/api/recorder";
export const sessionPath = (sid: string) => `${root}/sessions/${encodeURIComponent(sid)}`;
export const turnPath = (sid: string, tid: string) => `${sessionPath(sid)}/turns/${encodeURIComponent(tid)}`;
export const bodyPath = (sid: string, eid: string, kind: string) =>
  `${sessionPath(sid)}/exchanges/${encodeURIComponent(eid)}/${kind}`;

export function useRecorderStatus() {
  return useQuery({ networkMode: "always", queryKey: ["recorder", "status"], queryFn: ({ signal }) => api.get<RecorderStatus>(root, { signal }),
    refetchInterval: ({ state }) => state.data?.operation?.state === "running" ? 1000 : false });
}
export function useDetail(sid: string, live: boolean) {
  return useQuery({ networkMode: "always", queryKey: ["recorder", "session", sid], enabled: !!sid, retry: false,
    queryFn: ({ signal }) => api.get<Detail>(sessionPath(sid), { signal }), refetchInterval: live ? 1500 : false });
}
export function useResult(sid: string, tid: string, indexed: boolean, live: boolean) {
  return useQuery({ networkMode: "always", queryKey: ["recorder", "session", sid, "result", tid], enabled: indexed, retry: false,
    queryFn: ({ signal }) => api.get<ConfirmedResult>(turnPath(sid, tid) + "/result", { signal }), refetchInterval: live && indexed ? 1500 : false });
}
const limit = 65536;
export function useBody(sid: string, eid: string, kind: "request" | "response", live: boolean) {
  return useQuery({ networkMode: "always", queryKey: ["recorder", "session", sid, "exchange", eid, kind, limit], enabled: !!eid, retry: false,
    queryFn: ({ signal }) => api.get<BodyPreview>(bodyPath(sid, eid, kind) + `?limit=${limit}`, { signal }),
    refetchInterval: live && kind === "response" ? 1500 : false });
}
