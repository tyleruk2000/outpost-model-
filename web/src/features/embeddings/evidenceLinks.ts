export const trainEncoderPath = (id: string) => `/train?${new URLSearchParams({ kind: "embedding", bundle: id })}`;

export function prepareEvidencePath(bundleId: string, evidence?: { question?: string; passage?: string }) {
  const path = `/embeddings/${encodeURIComponent(bundleId)}`;
  const search = new URLSearchParams();
  if (evidence?.question) search.set("question", evidence.question);
  if (evidence?.passage) search.set("passage", evidence.passage);
  return search.size ? `${path}?${search}` : path;
}

export type LabelImportBase = { bundle_id: string; corpus_id: string };

export function labelImportState({ bundle_id, corpus_id }: LabelImportBase) {
  return { labelImportBase: { bundle_id, corpus_id } };
}
