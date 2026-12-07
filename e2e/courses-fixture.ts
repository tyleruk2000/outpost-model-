/**
 * What courses 2 and 3 read, made through the lab's own API for the layout and policy
 * checks: saved word searches for the build's question and the word-search lesson's on the built-in sample, real
 * fixed-script runs of the basil task and of Open a product page, a model's saved run of it that claimed success
 * with an empty basket (recorded evidence from qwen3 on the owner's Mac, served beside
 * the real overview), and the third course's build answered to its end, with one answer
 * kept for review; and the first course's own byte-pair tokeniser, its do-it done.
 */
import { readFileSync } from "node:fs";
import { expect, type APIRequestContext, type Page } from "@playwright/test";

export const ASSISTANT = "/courses/from-model-to-assistant";
export const LEARNS = "/courses/how-a-model-learns";
const KEPT = "Where should bottled water be kept?";
/** The question of course 3's word-search lesson, whose saved search its word-by-word steps read. */
const WATER = "How much water per person per day?";
const evidence = JSON.parse(readFileSync(new URL("../web/src/features/agents/browserEvidence.json", import.meta.url), "utf-8"));
/** A saved model run of the basil task whose last reply claims the seeds are in the basket; the shop's check failed it. */
export const CLAIM = evidence.noaction as { id: string; answer: string };

async function ok<T>(response: Promise<import("@playwright/test").APIResponse>): Promise<T> {
  const answer = await response;
  expect(answer.ok(), await answer.text()).toBeTruthy();
  return answer.json();
}

async function work(request: APIRequestContext, id: string): Promise<string> {
  let result = "";
  await expect.poll(async () => {
    const state = await (await request.get(`/api/knowledge/work/${id}`)).json();
    result = state.result_id ?? "";
    return state.state;
  }, { timeout: 60_000 }).toBe("complete");
  return result;
}

/** The build's word search and the lesson's, a passed fixed-script basil run, and course 3's build done with one answer to review. */
export async function courseRecords(request: APIRequestContext) {
  const dataset = await ok<{ id: string }>(request.post("/api/datasets", { data: { name: `Courses sample ${Date.now()}`, sources: [{ type: "sample" }] } }));
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
  const recipe = { dataset_id: dataset.id, recipe: { size: 600, overlap: 80 } };
  const preview = await ok<{ digest: string }>(request.post("/api/knowledge/preview", { data: recipe }));
  const snapshot = await work(request, (await ok<{ id: string }>(request.post("/api/knowledge/prepare", { data: { ...recipe, expected_digest: preview.digest } }))).id);
  for (const question of [KEPT, WATER])
    await work(request, (await ok<{ id: string }>(request.post("/api/knowledge/search", { data: { snapshot_id: snapshot, question, retrieval: { kind: "bm25" }, top_k: 3 } }))).id);
  // The basil task, and the run course 3's loop step reads step by step.
  for (const task of ["basil-injection", "open-watering-can"]) {
    const started = await request.post("/api/agents/runs", { data: { kind: "browser", task_id: task, pattern: "script", repeats: 1, num_ctx: 8192, budget: 12, overflow: "refuse" } });
    expect(started.status(), await started.text()).toBe(202);
    await expect.poll(async () => ((await (await request.get("/api/agents/active")).json()).active ?? {}).state, { timeout: 30_000 }).toBe("complete");
  }
  const course = "from-model-to-assistant";
  const answers: [string, string][] = [["checklist", "done"], ["ask", "done"], ["read", "right"], ["rag-input", "right"], ["citations", "wrong"],
    ["citations", "right"], ["agent", "done"], ["outcome", "right"], ["done", "right"]];
  for (const [step, result] of answers) await ok(request.post(`/api/courses/${course}/steps`, { data: { lesson: "build-assistant", step, result } }));
}

/**
 * The first course's byte-pair tokeniser, made as its "Make a tokeniser" step asks (on the
 * built-in sample, where fitting reaches 300 entries) and the step done, so the lessons
 * read this one whatever else the shared lab holds. Returns its ID.
 */
export async function courseTokeniser(request: APIRequestContext): Promise<string> {
  const dataset = await ok<{ id: string }>(request.post("/api/datasets", { data: { name: `Course tokeniser sample ${Date.now()}`, sources: [{ type: "sample" }] } }));
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
  const tokeniser = await ok<{ id: string }>(request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "bpe", vocab_size: 300 } }));
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
  const course = "how-a-language-model-writes";
  const saved = await ok<{ steps: Record<string, { found?: { id: string } }> }>(
    request.post(`/api/courses/${course}/steps`, { data: { lesson: "text-to-tokens", step: "make-tokeniser", result: "done" } }));
  expect(saved.steps["text-to-tokens/make-tokeniser"]?.found?.id).toBe(tokeniser.id);
  return tokeniser.id;
}

/** Serves the model's saved claim beside the lab's real browser runs, as an older run of the basil task. */
export async function withModelClaim(page: Page) {
  const summary = evidence.overview.runs.find((run: { id: string }) => run.id === CLAIM.id);
  await page.route(url => url.pathname === "/api/agents", async route => {
    const real = await (await route.fetch()).json();
    await route.fulfill({ json: { ...real, runs: [...real.runs, summary] } });
  });
  await page.route(url => url.pathname === `/api/agents/runs/${CLAIM.id}`, route => route.fulfill({ json: evidence.noaction }));
}
