import type { APIRequestContext, APIResponse } from "@playwright/test";

/**
 * Delete a dataset, tokeniser or saved n-gram model the one way the lab offers it: the shared
 * preview, then the confirmation with the preview's token (server `modellab/deletion.py`).
 * The older direct DELETE routes for these were removed on 7 December 2026.
 */
export async function deleteThroughPreview(request: APIRequestContext, kind: "dataset" | "tokeniser" | "ngram-model", id: string): Promise<APIResponse> {
  const preview = await request.get(`/api/deletions/${kind}/${id}`);
  if (!preview.ok()) return preview;
  const { token } = await preview.json() as { token: string };
  return request.post(`/api/deletions/${kind}/${id}`, { data: { token } });
}
