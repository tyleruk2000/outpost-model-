import { readFileSync } from "node:fs";
import { type AddressInfo } from "node:net";
import { createServer } from "node:http";
import { type APIRequestContext, type APIResponse, type Page, expect, test } from "@playwright/test";
import { ASSISTANT, courseRecords, LEARNS, withModelClaim } from "./courses-fixture";
import { savedQwenRun } from "./learn-lookup-fixture";
import { ownQwenSteps } from "./own-qwen-fixture";
import { waitForRun } from "./helpers/records";

// The lab sends a Content-Security-Policy and X-Frame-Options on every response
// (server/modellab/hosts.py). Every screen must work under that policy unchanged, and no
// page on another site may show the lab in a frame.

async function json(response: Promise<APIResponse>) {
  const answer = await response;
  expect(answer.ok(), await answer.text()).toBeTruthy();
  return answer.json();
}

/** A small finished GPT run and an n-gram model on authored text, so the screens that read one have one. */
async function records(request: APIRequestContext) {
  const text = Array.from({ length: 30 }, (_, index) => `Line ${index}: the hen planted the wheat and the cat slept.`).join("\n");
  const dataset = await json(request.post("/api/datasets", { data: { name: `Policy hen story ${Date.now()}`, sources: [{ type: "text", title: "Hen", text }] } }));
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const tokeniser = await json(request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } }));
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const run = await json(request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 16, block_size: 16,
    batch_size: 2, dropout: 0, steps: 6, checkpoint_interval: 3, eval_interval: 3, eval_iters: 1, learning_rate: 0.003,
    warmup_steps: 0, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "The", seed: 92,
  } } }));
  await waitForRun(request, run.id);
  return { dataset: dataset.id as string, tokeniser: tokeniser.id as string, run: run.id as string };
}

/** Collect every policy violation the page reports, from the event and from the console. */
async function watch(page: Page): Promise<string[]> {
  const found: string[] = [];
  page.on("console", message => { if (/Content Security Policy/i.test(message.text())) found.push(message.text()); });
  await page.exposeFunction("reportViolation", (text: string) => found.push(text));
  await page.addInitScript(() => {
    document.addEventListener("securitypolicyviolation", event =>
      void (window as unknown as { reportViolation: (text: string) => void }).reportViolation(
        `${event.effectiveDirective} ${event.blockedURI} ${event.sourceFile}:${event.lineNumber}`));
  });
  return found;
}

test("no screen reports a Content-Security-Policy violation", async ({ page, request }) => {
  // The walk visits every screen. It took 1.9 minutes alone at load 32 on 28 December 2026
  // and ran out of 240 s twice at load 61 once five more screens had been added.
  test.setTimeout(480_000);
  const { dataset, tokeniser, run } = await records(request);
  await courseRecords(request);
  await withModelClaim(page);
  const violations = await watch(page);
  const screens = [
    // The start screen first, so its guided-course strip shows on every screen after it.
    "/", "/start", "/datasets", `/datasets/${dataset}`, "/tokenisers", `/tokenisers/${tokeniser}`, "/tokenisers/compare",
    "/train", "/train/lesson", "/train/experiments", "/train/fine-tune", "/train/chat-tuning", "/runs", `/runs/${run}`,
    `/runs/${run}/one-step`, `/runs/${run}/timeline`, `/explore?run=${run}&step=6`, `/explore?run=${run}&step=6&panel=attention`,
    `/microscope?run=${run}&step=6`, `/intervene?run=${run}&step=6`, `/inference?run=${run}&step=6`, `/chat?run=${run}&step=6`, "/ngram", "/classic", "/model-tree", "/hub-model", "/hub-model/card", "/hub-model/code", "/hub-model/run", "/hub-model/yourself", "/hub-model/kinds", "/embeddings",
    "/embeddings/evaluate", "/knowledge", "/knowledge/practice", "/knowledge/changed-note", "/knowledge/thinking",
    "/knowledge/thinking/steps", "/knowledge/learn-or-look-up", "/learn", "/learn/follow",
    "/tiny-laboratory", "/agents", "/agents/team", "/agents/workflows", "/agents/browser", "/evaluation", "/evaluation/score", "/distil", "/edge", "/coding-laboratory", "/coding-lab.html", "/guides", "/guides/concepts-learn-or-look-up", "/recorder", "/downloads",
    "/storage", "/machines", "/map", "/resources", "/settings", "/courses", "/courses/how-a-language-model-writes",
    "/courses/how-a-language-model-writes/next-token?step=4", "/courses/how-a-language-model-writes/review",
    "/courses/how-a-language-model-writes/tokens-to-numbers?step=6", "/courses/how-a-language-model-writes/context-window?step=2",
    `${LEARNS}/one-training-step?step=2`, `${LEARNS}/held-back-text?step=3`,
    LEARNS, `${LEARNS}/loss-and-ln-v?step=5`, `${LEARNS}/descent-on-your-run?step=3`, `${LEARNS}/one-training-step?step=6`,
    `${LEARNS}/loss-and-ln-v?step=2`, `${LEARNS}/loss-and-ln-v?step=4`, `${LEARNS}/one-training-step?step=5`, `${LEARNS}/held-back-text?step=1`,
    `${LEARNS}/held-back-text?step=5`, `${LEARNS}/held-back-text?step=6`, `${LEARNS}/fine-tuning-and-adapters?step=4`,
    `${LEARNS}/fine-tuning-and-adapters?step=7`, `${ASSISTANT}/conversations-as-text?step=4`,
    `${LEARNS}/build-fine-tune`, `${LEARNS}/build-fine-tune?step=5`, `${LEARNS}/review`,
    ASSISTANT, `${ASSISTANT}/injection-and-workflows?step=2`, `${ASSISTANT}/agent-loop?step=2`,
    `${ASSISTANT}/word-search?step=6`, `${ASSISTANT}/word-search?step=7`, `${ASSISTANT}/word-search?step=8`, `${ASSISTANT}/agent-loop?step=4`,
    `${ASSISTANT}/agent-loop?step=7`, `${ASSISTANT}/injection-and-workflows?step=3`, `${ASSISTANT}/meaning-search?step=6`, `${ASSISTANT}/build-assistant?step=3`,
    `${ASSISTANT}/build-assistant?step=7`, `${ASSISTANT}/review`, `${ASSISTANT}/build-assistant?step=end`,
    "/runs/000000000000", "/nothing-here",
  ];
  for (const screen of screens) {
    const response = await page.goto(screen);
    expect(response?.headers()["content-security-policy"], screen).toContain("frame-ancestors 'none'");
    await expect(page.locator("#root")).not.toBeEmpty();
    // Let the screen's requests and lazy parts (Mermaid diagrams, the code editor) finish.
    await page.waitForLoadState("networkidle").catch(() => undefined);
    await page.waitForTimeout(300);
    expect(violations, `after ${screen}`).toEqual([]);
  }
  // A lesson's states: wrong-answer feedback, the hint, right-answer feedback, a source opened, a review answer.
  const main = page.getByRole("main");
  await page.goto(`${LEARNS}/loss-and-ln-v?step=3`);
  const box = main.getByRole("textbox", { name: "Your answer", exact: true });
  await box.fill("3");
  await box.press("Enter");
  await expect(main.getByRole("group", { name: "Not quite: 3 is too high" })).toBeVisible();
  await main.getByRole("button", { name: "Show a hint", exact: true }).click();
  await box.fill("0");
  await box.press("Enter");
  await expect(main.getByRole("group", { name: /^Right: 0/ })).toBeVisible();
  await page.goto(`${ASSISTANT}/injection-and-workflows?step=2`);
  await main.getByText("Source", { exact: true }).click();
  await expect(main.getByRole("link", { name: "OWASP, “LLM01:2025 Prompt Injection”" })).toBeVisible();
  await page.goto(`${ASSISTANT}/review`);
  await main.getByRole("button", { name: /^Only which passage it points to/ }).click();
  await main.getByRole("button", { name: "Check", exact: true }).click();
  await expect(main.getByRole("group", { name: "Right", exact: true })).toBeVisible();
  await page.waitForTimeout(300);
  expect(violations, "after a lesson's feedback, hint, source and review").toEqual([]);
  // The grouped menu, folded and open, at phone width.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/storage");
  const menu = page.getByRole("button", { name: /^Menu/ });
  await menu.click();
  await expect(menu).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Storage", exact: true })).toBeVisible();
  // Into the menu by keyboard, then Escape closes it and gives focus back to the button.
  await page.keyboard.press("Tab");
  await page.keyboard.press("Escape");
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  await expect(menu).toBeFocused();
  expect(violations, "after the phone menu").toEqual([]);
});

test("the chat lesson's export section and its import preview report no violation", async ({ page, baseURL }) => {
  // A saved chat lesson run needs the Qwen bundle, so, as in chat-tuning-export.spec.ts,
  // the run's reads are the web tests' recorded replies and the export status is the one
  // the server returned for a real export. Preview is answered here; Import is never sent.
  const read = (name: string) => JSON.parse(readFileSync(new URL(`../web/src/features/tuning/${name}`, import.meta.url), "utf-8"));
  const f = read("contractExamples.test.json"), real = read("exportStatus.test.json");
  const id: string = f.run_evidence.run_id;
  const exportPath = `/api/chat-tuning/runs/${id}/steps/1/export`;
  const answers: Record<string, unknown> = {
    [`/api/chat-tuning/runs/${id}`]: { ...f.run_evidence, saved_steps: [0, 1] },
    [`/api/chat-tuning/runs/${id}/steps/1`]: f.step_evidence,
    [`/api/chat-tuning/runs/${id}/comparison`]: f.comparison_pending,
    [`/api/runs/${id}`]: { id, kind: "chat_tuning", status: "finished", step: 12, checkpoints: [0, 1], config: {}, snapshots: [], error: null },
    [exportPath]: { ...real, step: 1 },
  };
  const plan = { name: real.ollama.name, exists: false, host: "127.0.0.1:11434", gguf: "/x/merged-f16.gguf", bytes: 1198182240,
    sha256: real.convert.files["merged-f16.gguf"].sha256, remove: "ollama rm " + real.ollama.name, modelfile: "FROM ../gguf/merged-f16.gguf\n" };
  const writes: string[] = [];
  await page.route("**/api/**", async route => {
    const url = new URL(route.request().url());
    if (url.origin !== new URL(baseURL!).origin) return route.abort();
    if (route.request().method() === "POST") {
      writes.push(url.pathname);
      return url.pathname === exportPath + "/ollama-preview" ? route.fulfill({ json: plan }) : route.abort();
    }
    return url.pathname in answers ? route.fulfill({ json: answers[url.pathname] }) : route.continue();
  });
  const violations = await watch(page);
  const response = await page.goto(`/train/chat-tuning?run=${id}&step=1`);
  expect(response?.headers()["content-security-policy"]).toContain("frame-ancestors 'none'");
  const section = page.getByRole("region", { name: "Export step 1 to Ollama" });
  await expect(section.getByText("Verified for Ollama.")).toBeVisible();
  await section.getByRole("button", { name: "Preview import", exact: true }).click();
  await expect(page.getByRole("region", { name: "Import preview" })).toBeVisible();
  await page.getByRole("region", { name: "Import preview" }).getByText("The Modelfile it will use").click();
  await page.waitForLoadState("networkidle").catch(() => undefined);
  await page.waitForTimeout(300);
  expect(violations).toEqual([]);
  expect(writes).toEqual([exportPath + "/ollama-preview"]);
});

test("own Qwen training, its comparison and export, and a saved Qwen learn-or-look-up run report no violation", async ({ page }) => {
  // These need the owner's switch or Qwen's weights, so their answers are the fixtures'
  // (own-qwen-fixture.ts, learn-lookup-fixture.ts); the examples are saved through the real page.
  await ownQwenSteps(page, { training: "completed", comparison: "completed", export: "completed" });
  const violations = await watch(page);
  await page.goto("/train/fine-tune?origin=qwen");
  await page.getByRole("button", { name: "Use the worked example", exact: true }).click();
  await page.getByRole("button", { name: "Check examples", exact: true }).click();
  await page.getByLabel("I have reviewed every reference answer", { exact: true }).check();
  await page.getByLabel("Allow private files for this save", { exact: true }).check();
  await page.getByRole("button", { name: "Save examples", exact: true }).click();
  await page.getByLabel("Allow private files for this preparation", { exact: true }).check();
  await page.getByRole("button", { name: "Prepare examples", exact: true }).click();
  await page.getByLabel("Allow private files for this training", { exact: true }).check();
  await page.getByRole("button", { name: "Start short training", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Saved run: 12 of 12 updates", exact: true })).toBeVisible();
  await page.getByLabel("Allow private files for this comparison", { exact: true }).check();
  await page.getByRole("button", { name: "Compare on held-back rows", exact: true }).click();
  await expect(page.getByRole("table", { name: "Replies side by side" })).toBeVisible();
  await expect(page.getByText("Verified for Ollama.")).toBeVisible();
  expect(violations, "own Qwen examples").toEqual([]);
  await page.unrouteAll({ behavior: "ignoreErrors" });
  await savedQwenRun(page);
  await page.goto("/knowledge/learn-or-look-up");
  await expect(page.getByRole("table", { name: "Qwen answers against snapshot 2", exact: true })).toBeVisible();
  await page.getByText("Every answer with its exact input", { exact: true }).click();
  await page.waitForTimeout(300);
  expect(violations, "a saved Qwen run").toEqual([]);
});

test("a page on another site cannot show the lab in a frame", async ({ page, baseURL }) => {
  await page.goto("/storage");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  // Another web server on this machine, at another port (as in the security review),
  // whose page tries to lay the lab's Storage screen under its own.
  const elsewhere = createServer((_request, response) => {
    response.writeHead(200, { "Content-Type": "text/html" });
    response.end(`<!doctype html><title>Elsewhere</title><iframe src="${baseURL}/storage" width="800" height="600"></iframe>`);
  });
  await new Promise<void>(resolve => elsewhere.listen(0, "127.0.0.1", resolve));
  try {
    await page.goto(`http://127.0.0.1:${(elsewhere.address() as AddressInfo).port}/`);
    const frame = page.frames().find(candidate => candidate !== page.mainFrame());
    expect(frame).toBeDefined();
    // The browser refuses to show it: the frame holds the browser's error page, not the lab.
    await expect.poll(() => frame!.url()).toMatch(/^chrome-error:/);
    await expect(frame!.locator("#root")).toHaveCount(0);
  } finally {
    elsewhere.close();
  }
});
