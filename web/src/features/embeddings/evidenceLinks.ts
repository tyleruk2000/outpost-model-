export const trainEncoderPath = (id: string) => `/train?${new URLSearchParams({ kind: "embedding", bundle: id })}`;

export function prepareEvidencePath(bundleId: string, evidence?: { question?: string; passage?: string }) {
  const path = `/embeddings/${encodeURIComponent(bundleId)}`;
  const search = new URLSearchParams();
  if (evidence?.question) search.set("question", evidence.question);
  if (evidence?.passage) search.set("passage", evidence.passage);
  return search.size ? `${path}?${search}` : path;
}
