import type { APIRequestContext, APIResponse } from "@playwright/test";

/**
 * Delete a dataset, tokeniser, saved n-gram model, temporary upload, run, run's snapshots or
 * recorder capture the one way the lab offers it: the shared preview, then the confirmation
 * with the preview's token (server
 * `modellab/deletion.py`). The older direct DELETE routes for the first three were removed
 * on 6 December 2026, the uploads' one after security review 5, and those for runs, run
 * snapshots and recorder captures on 18 December 2026.
 */
export async function deleteThroughPreview(request: APIRequestContext, kind: "dataset" | "tokeniser" | "ngram-model" | "upload" | "run" | "run-snapshots" | "recorder-session", id: string): Promise<APIResponse> {
  const preview = await request.get(`/api/deletions/${kind}/${id}`);
  if (!preview.ok()) return preview;
  const { token } = await preview.json() as { token: string };
  return request.post(`/api/deletions/${kind}/${id}`, { data: { token } });
}
