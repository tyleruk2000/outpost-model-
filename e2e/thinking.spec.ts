import { expect, test, type Page } from "@playwright/test";

/**
 * Thinking on and off, against a labelled fake of the lab's /api/thinking routes: no Ollama,
 * no model. The rest of the app (source excerpts, guides) is the real built lab.
 */
const root = "/api/thinking";
const digest = "d".repeat(64);
const question = { id: "multiply", kind: "arithmetic", text: "What is 17 multiplied by 24? Reply with the number only.",
  expected: "408", check: { type: "last_number", rule: "Right when the last number in the answer is 408." },
  why: "Synthetic fixture question." };
const overview = (runs: unknown[]) => ({ questions: [question], settings: { max_new_tokens: 2048, num_ctx: 4096, seed: 1 }, runs,
  runs_total: runs.length, active: null, marks: { is_think_set: "Set when think was sent.", think_value: "The value of think.", think_switch: "Added when on.",
    no_think: "Added when off.", think_tag: "Opens thinking.", think_end: "Closes thinking.", earlier_thinking: "Earlier thinking." } });
const connection = { version: "fixture", endpoint: "http://127.0.0.1:11434", local_only_attested: true, listing_truncated: false,
  models: [{ model: "fixture:thinking", digest, architecture: "qwen3", capabilities: ["completion", "thinking"], context_length: 40960,
    template: "fixture", template_sha256: "e".repeat(64), details: {}, thinking: true, renders: false,
    template_lines: [{ number: 1, text: "<|im_start|>user", marks: [] }, { number: 2, text: "{{- \" \"}}/no_think", marks: ["no_think"] }] }] };
const runId = (think: boolean) => (think ? "a" : "b").repeat(32);
const jobId = (think: boolean) => (think ? "1" : "2").repeat(32);
function record(think: boolean) {
  const thinking = think ? ["Synthetic", " fixture", " thinking."] : [];
  const answer = [think ? "408" : "418"];
  const pieces = [...thinking.map((text, i) => [50 + i * 10, "thinking", text]), ...answer.map(text => [think ? 400 : 20, "answer", text])];
  return { version: 1, id: runId(think), created_at: "2026-12-06T10:00:00Z", state: "complete", error: null, question, think,
    settings: { max_new_tokens: 2048, num_ctx: 4096, seed: 1 },
    model: { model: "fixture:thinking", digest, version: "fixture", architecture: "qwen3", context_length: 40960, template_sha256: "e".repeat(64), capabilities: ["completion", "thinking"] },
    request: { model: "fixture:thinking", think }, messages: [{ role: "user", content: question.text }],
    rendered_prompt: null,
    reply: { thinking: thinking.join(""), content: answer[0], done_reason: "stop",
      metrics: { prompt_eval_count: think ? 27 : 33, eval_count: think ? 9 : 2, total_duration: 5e8, load_duration: 1e6, prompt_eval_duration: 4e6, eval_duration: 4e8 } },
    pieces, timing: { wall_ms: think ? 420 : 30, first_piece_ms: pieces[0]![0], first_thinking_ms: think ? 50 : null,
      first_answer_ms: think ? 400 : 20, last_piece_ms: pieces.at(-1)![0], thinking_pieces: thinking.length, answer_pieces: 1 },
    check: { right: think, found: answer[0], rule: question.check.rule }, digest: "f".repeat(64) };
}
const summary = (think: boolean) => ({ id: runId(think), created_at: "2026-12-06T10:00:00Z", state: "complete", question_id: "multiply", think,
  model: "fixture:thinking", digest, right: think, eval_count: think ? 9 : 2, prompt_eval_count: think ? 27 : 33, done_reason: "stop",
  wall_ms: think ? 420 : 30, first_answer_ms: think ? 400 : 20, thinking_pieces: think ? 3 : 0, answer_pieces: 1 });
const job = (think: boolean, state: string) => ({ id: jobId(think), state, question_id: "multiply", model: "fixture:thinking", digest, think,
  started_at: "2026-12-06T10:00:00Z", run_id: state === "complete" ? runId(think) : null, error: null,
  thinking: state === "running" ? "Synthetic fixture thinking so far" : "", content: "", pieces: 1, elapsed_ms: state === "running" ? 120 : null });

async function fake(page: Page, baseURL: string, { ollamaDown = false } = {}) {
  const origin = new URL(baseURL).origin;
  const runs: unknown[] = [];
  const polls: Record<string, number> = {};
  const posts: string[] = [];
  await page.context().route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === origin) return route.fallback();
    return route.abort();
  });
  await page.route(url => url.pathname === root || url.pathname.startsWith(root + "/"), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const send = (body: unknown, status = 200) => route.fulfill({ status, json: body });
    if (req.method() !== "GET") posts.push(`${req.method()} ${path}`);
    if (path === root) return send(overview(runs));
    if (path === `${root}/connect`) return ollamaDown
      ? send({ error: { code: "ollama_connection", message: "The lab could not read from local Ollama.", hint: "Check that your local Ollama process is running and try again." } }, 502)
      : send(connection);
    if (path === `${root}/runs` && req.method() === "POST") return send(job(req.postDataJSON().think, "running"), 202);
    for (const think of [true, false]) {
      if (path === `${root}/jobs/${jobId(think)}`) {
        polls[path] = (polls[path] ?? 0) + 1;
        if (polls[path]! < 3) return send(job(think, "running"));
        if (!runs.some(item => (item as { think: boolean }).think === think)) runs.unshift(summary(think));
        return send(job(think, "complete"));
      }
      if (path === `${root}/runs/${runId(think)}`) return send(record(think));
    }
    return send({ error: { code: "not_in_fixture", message: path } }, 404);
  });
  return posts;
}

for (const theme of ["Light", "Dark"] as const) {
  for (const width of [390, 1280]) {
    test(`thinking on and off against a fake /api/thinking at ${width}px in ${theme.toLowerCase()}`, async ({ page, baseURL }) => {
      const errors: string[] = [];
      page.on("pageerror", error => errors.push(error.message));
      const posts = await fake(page, baseURL!);
      await page.setViewportSize({ width, height: 900 });
      await page.goto("/knowledge/thinking");
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).click();
      await expect(page.getByRole("heading", { name: "Thinking on and off", exact: true })).toBeVisible();
      await expect(page.getByText("Not run yet", { exact: true })).toHaveCount(2);
      expect(posts).toEqual([]);
      await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
      await page.getByRole("combobox", { name: "Installed Ollama model", exact: true }).selectOption(`fixture:thinking@${digest}`);
      await expect(page.getByRole("list", { name: "Chat template lines", exact: true })).toBeVisible();
      await page.getByRole("button", { name: "Run with thinking", exact: true }).press("Enter");
      await expect(page.getByLabel("Thinking text so far", { exact: true })).toContainText("Synthetic fixture thinking so far");
      await expect(page.getByLabel("With thinking: thinking text", { exact: true })).toHaveText("Synthetic fixture thinking.");
      await page.getByRole("button", { name: "Run without thinking", exact: true }).press("Enter");
      await expect(page.getByLabel("Without thinking: answer text", { exact: true })).toHaveText("418");
      const withThinking = page.getByRole("region", { name: "With thinking", exact: true });
      await expect(withThinking.getByText("Right", { exact: true })).toBeVisible();
      await expect(page.getByRole("region", { name: "Without thinking", exact: true }).getByText("Wrong", { exact: true })).toBeVisible();
      await expect(withThinking.getByRole("img", { name: /of the 4,096-token window/ })).toBeVisible();
      await expect(page.getByText(/Only the answer with thinking was right/)).toBeVisible();
      await expect(page.getByRole("table", { name: "Saved thinking runs", exact: true })).toBeVisible();
      expect(posts.filter(item => item.endsWith("/runs"))).toHaveLength(2);
      // The run button keeps a visible focus ring after keyboard use, and nothing scrolls sideways.
      await page.getByRole("button", { name: "Run with thinking", exact: true }).focus();
      await expect(page.getByRole("button", { name: "Run with thinking", exact: true })).toBeFocused();
      expect(await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      expect(errors).toEqual([]);
    });
  }
}

test("says so on screen when the fake /api/thinking reports Ollama not running", async ({ page, baseURL }) => {
  await fake(page, baseURL!, { ollamaDown: true });
  await page.setViewportSize({ width: 390, height: 900 });
  await page.goto("/knowledge/thinking");
  await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
  await expect(page.getByText("The lab could not read from local Ollama.", { exact: true })).toBeVisible();
  await expect(page.getByText(/If Ollama is not running, start it/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Run with thinking", exact: true })).toBeDisabled();
});
