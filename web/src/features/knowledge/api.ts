import { api } from "../../api/client";
import type {
  Catalogue, Collection, DeletePreview, EvidenceMap, JobStatus, MiniLMSetup, OllamaConnection, PinnedEncoder, PinnedNative,
  PromptPreview, PromptRequest, Recipe, Retrieval, SearchReceipt, Snapshot,
} from "./types";

export const knowledgeKey = ["knowledge"] as const;
export const catalogueKey = [...knowledgeKey, "catalogue"] as const;
const base = "/api/knowledge";
const path = (collection: Collection | "work", id: string) => `${base}/${collection}/${encodeURIComponent(id)}`;
export const knowledgePath = (collection: Collection | "work", id: string) => `/knowledge/${collection}/${encodeURIComponent(id)}`;
export const evidenceId = (id: string) => /^[a-f0-9]{32}$/.test(id);
/** Knowledge with a saved scratch encoder chosen under Find passages (read by `encoderHandoff`). */
export const knowledgeEncoderPath = (runId: string, step: number) =>
  `/knowledge?${new URLSearchParams({ encoder: runId, encoder_step: String(step) })}`;
export function encoderHandoff(params: URLSearchParams): { run_id: string; step: number } | undefined {
  const runId = params.get("encoder") ?? "";
  const step = Number(params.get("encoder_step") ?? "");
  return /^[a-f0-9]{12}$/.test(runId) && params.get("encoder_step") && Number.isInteger(step) && step >= 0 ? { run_id: runId, step } : undefined;
}
type Signal = { signal: AbortSignal };
type PreviewRequest = { dataset_id: string; recipe: Recipe; confirm_private: boolean };
type SearchRequest = { snapshot_id: string; question: string; retrieval: Retrieval; top_k: number; confirm_private: boolean };

const cursors: Record<Collection, string> = { snapshots: "snapshot_after", searches: "search_after", comparisons: "comparison_after" };
export function catalogueQuery(after?: { collection: Collection; id: string }) {
  const query = new URLSearchParams({ limit: "20" });
  if (after) query.set(cursors[after.collection], after.id);
  return {
    queryKey: [...catalogueKey, query.toString()] as const,
    queryFn: ({ signal }: Signal) => api.get<Catalogue>(`${base}?${query}`, { signal }),
  };
}
export function evidenceQuery<K extends Collection>(collection: K, id: string) {
  return {
    queryKey: [...knowledgeKey, collection, id] as const,
    enabled: evidenceId(id),
    staleTime: Infinity,
    queryFn: ({ signal }: Signal) => api.get<EvidenceMap[K]>(path(collection, id), { signal }),
  };
}
export function workQuery(id: string) {
  return {
    queryKey: [...knowledgeKey, "work", id] as const,
    enabled: evidenceId(id), staleTime: Infinity, retry: false,
    queryFn: ({ signal }: Signal) => api.get<JobStatus>(path("work", id), { signal }),
    refetchInterval: (query: { state: { data: JobStatus | undefined; status: string } }) =>
      query.state.status !== "error" && activeJob(query.state.data) ? 650 : false as const,
  };
}
export const activeJob = (job: JobStatus | undefined) => job?.state === "running" || job?.state === "stopping";
export const resultCollection = { prepare: "snapshots", search: "searches", compare: "comparisons" } as const;
const preview = (body: PreviewRequest) => api.post<Snapshot>(base + "/preview", body);
const prepare = (body: PreviewRequest & { expected_digest: string }) => api.post<JobStatus>(base + "/prepare", body);
const search = (body: SearchRequest) => api.post<JobStatus>(base + "/search", body);
const minilmSetup = () => api.get<MiniLMSetup>(base + "/minilm/setup");
const connect = () => api.post<OllamaConnection>(base + "/ollama/connect", {});
type PinRequest = { run_id: string; step: number; confirm_private: boolean };
const pinNative = (body: PinRequest) => api.post<PinnedNative>(base + "/models/pin", { ...body, kind: "native" });
const pinEncoder = (body: PinRequest) => api.post<PinnedEncoder>(base + "/models/pin", { ...body, kind: "scratch_encoder" });
const prompt = (body: PromptRequest) => api.post<PromptPreview>(base + "/prompt-preview", body);
const compare = (body: PromptRequest & { expected_prompt_digest: string }) => api.post<JobStatus>(base + "/compare", body);
const stop = (id: string) => api.delete<JobStatus>(path("work", id));
const exportCopy = (collection: Collection, id: string, confirm_private: boolean) =>
  api.postBlob(path(collection, id) + "/export", { confirm_private });
const deletePreview = (collection: Collection, id: string) => api.get<DeletePreview>(path(collection, id) + "/delete-preview");
const deleteCopy = (collection: Collection, id: string, cascade: string[]) =>
  api.post<{ deleted: true }>(path(collection, id) + "/delete", { cascade });

export const knowledge = { preview, prepare, search, minilmSetup, connect, pinNative, pinEncoder, prompt, compare, stop, exportCopy, deletePreview, deleteCopy };
export function promptSearch(search: SearchReceipt): Retrieval {
  const method = search.retrieval;
  if (method.kind === "scratch_encoder") {
    return { kind: method.kind, run_id: method.run_id, step: method.step, expected_revision: method.revision };
  }
  return { kind: method.kind };
}
