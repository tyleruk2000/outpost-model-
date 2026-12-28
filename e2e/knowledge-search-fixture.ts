/**
 * A real saved word search (BM25) made through the lab's routes, and the same receipt shown as
 * each other kind of search, so a spec can draw every kind's flow of steps (lab-e5i phase 6).
 * The other kinds' steps and times are not invented: the scratch encoder's are those of the
 * server-made `searchFixture.json` (server/tests/test_knowledge_search_fixture.py), MiniLM's
 * those of a real MiniLM search recorded in the practice example, each with its own identity
 * and time to search. Only the flow, the receipt's title and its timings table read them; the
 * passages and scores stay the word search's.
 */
import { readFileSync } from "node:fs";
import { expect, type APIRequestContext, type Page } from "@playwright/test";
import { createDataset } from "./helpers/records";

const read = (path: string) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf-8"));

async function json(request: APIRequestContext, method: "get" | "post", url: string, data?: unknown) {
  const response = await request[method](url, data === undefined ? undefined : { data });
  expect(response.ok(), await response.text()).toBeTruthy();
  return response.json();
}

async function settled(request: APIRequestContext, id: string) {
  let job: { state: string; result_id: string | null } = { state: "running", result_id: null };
  await expect.poll(async () => (job = await json(request, "get", `/api/knowledge/work/${id}`)).state).toBe("complete");
  return job.result_id!;
}

/** A saved word search of a small public note set; returns its receipt's id. */
export async function savedWordSearch(request: APIRequestContext) {
  const dataset = await createDataset(request, { name: "Falcon notes for the search flow", private: false,
    sources: [{ type: "text", title: "Falcon note", text: "Falcon uses three servers. Its coordinator is Mira. The handbook is in the archive.\n".repeat(4) }] });
  const recipe = { size: 80, overlap: 8 };
  const snapshot = await json(request, "post", "/api/knowledge/preview", { dataset_id: dataset.id, recipe });
  const prepared = await json(request, "post", "/api/knowledge/prepare", { dataset_id: dataset.id, recipe, expected_digest: snapshot.digest });
  const snapshotId = await settled(request, prepared.id);
  const search = await json(request, "post", "/api/knowledge/search", { snapshot_id: snapshotId, question: "How many servers does Falcon use?",
    retrieval: { kind: "bm25" }, top_k: 3 });
  return settled(request, search.id);
}

/** Serve the saved search as `kind`, with that kind's recorded steps and times. */
export async function showAs(page: Page, id: string, kind: "scratch_encoder" | "base_minilm") {
  const fixture = read("../web/src/features/knowledge/searchFixture.json");
  const practice = read("../server/modellab/knowledge/practice/example.json");
  const minilm = practice.observations[0].search.original.branches.minilm;
  const shown = kind === "scratch_encoder"
    ? { retrieval: fixture.receipts.encoder.retrieval, timings: fixture.receipts.encoder.timings, elapsed_ms: fixture.receipts.encoder.elapsed_ms }
    : { retrieval: minilm.identity, timings: { source_load_ms: null, ...minilm.timings }, elapsed_ms: minilm.elapsed_ms };
  await page.route(url => url.pathname === `/api/knowledge/searches/${id}`, async route => {
    const receipt = await (await route.fetch()).json();
    await route.fulfill({ json: { ...receipt, ...shown } });
  });
}
