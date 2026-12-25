import { existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type APIRequestContext } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { widenText } from "./widen-text";

// The variable makes serve.mjs enrol the suite's temporary data folder, which changes the lab for
// every spec on that server; so this spec runs in its own step (.github/workflows/gates.yml):
// MODELLAB_E2E_RETENTION=1 pnpm --dir e2e exec playwright test checkpoint-retention-preview.spec.ts --trace off
test.skip(process.env.MODELLAB_E2E_RETENTION !== "1", "Requires the disposable managed browser lab");

async function savedRun(request: APIRequestContext) {
  const text = Array.from({ length: 28 }, (_, index) =>
    `Notebook entry ${index}. Three red boats turn slowly. A gull drops a shell by the pier.\n`).join("");
  const dataset = await request.post("/api/datasets", { data: {
    name: "Disposable retention notes", private: false, sources: [{ type: "text", title: "Notes", text }],
  } });
  expect(dataset.ok(), await dataset.text()).toBeTruthy();
  const prepared: DatasetInfo = await dataset.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${prepared.id}`)).json()).status).toBe("ready");
  const tokeniser = await request.post("/api/tokenisers", { data: { dataset_id: prepared.id, type: "char" } });
  expect(tokeniser.ok(), await tokeniser.text()).toBeTruthy();
  const tokens: TokeniserInfo = await tokeniser.json();
  const trained = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: prepared.id, tokeniser_id: tokens.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 12, batch_size: 2, dropout: 0, steps: 3, checkpoint_interval: 3, snapshot_interval: 1,
    eval_interval: 3, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "Notebook", warmup_steps: 0, seed: 91, save_initial: true,
  } } });
  expect(trained.ok(), await trained.text()).toBeTruthy();
  const run: RunInfo = await trained.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  return run.id;
}

test("protects verified saves from two tabs, previews actual sizes, then removes exactly the confirmed snapshots", async ({
  page, context, request, baseURL,
}, info) => {
  const root = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  expect((await (await request.get("/api/system")).json()).saved_source_protection).toBe(true);
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push("A request left the disposable lab");
    return route.abort("blockedbyclient");
  });
  const run = await savedRun(request);
  const runPath = `/api/runs/${run}`;
  const tabTokens: string[] = [];
  const receipts: { step: number; format: string; expected_revision: string }[] = [];
  // What the lab answered each protection request, named if Protect does not end protected.
  const answers: string[] = [];
  const watch = (tab: typeof page) => {
    tab.on("pageerror", error => errors.push(error.message));
    tab.on("request", outgoing => {
      const path = new URL(outgoing.url()).pathname;
      if (path.endsWith("/acquire")) tabTokens.push(outgoing.postDataJSON().tab);
      if (path.endsWith("/protection-receipt")) receipts.push(outgoing.postDataJSON());
    });
    tab.on("response", async reply => {
      const path = new URL(reply.url()).pathname;
      if (!path.endsWith("/protection-receipt") && !path.includes("/saved-source-protection/")) return;
      answers.push(`${reply.status()} ${path.split("/").at(-1)}${reply.ok() ? "" : ` ${(await reply.text().catch(() => "")).slice(0, 200)}`}`);
    });
    tab.on("requestfailed", outgoing => {
      if (outgoing.url().includes("protection")) answers.push(`failed ${new URL(outgoing.url()).pathname} ${outgoing.failure()?.errorText}`);
    });
  };
  // The protection status says what Protect did; a failure names it and the lab's answers.
  const protectedAs = async (tab: typeof page, words: string) => {
    const status = tab.getByRole("region", { name: "Saved step protection" }).getByRole("status");
    try {
      await expect(status).toHaveText(words);
    } catch (error) {
      const shown = await status.allTextContents().catch(() => []);
      throw new Error(`${(error as Error).message}\nProtection status shown: ${JSON.stringify(shown)}; ` +
        `focus ${await tab.evaluate(() => document.hasFocus())}; lab answered: ${JSON.stringify(answers)}`);
    }
  };

  watch(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/microscope?run=${run}&step=0&compare=3&view=embeddings`);
  const panel = page.getByRole("region", { name: "Embedding maps" });
  await expect(panel.getByRole("button", { name: "Analyse saved embeddings", exact: true })).toBeVisible();
  expect(receipts).toHaveLength(0);
  await panel.getByRole("combobox", { name: "Another saved frame" }).selectOption("2");
  await panel.getByRole("button", { name: "Add frame" }).press("Enter");
  await panel.getByRole("button", { name: "Analyse saved embeddings", exact: true }).press("Enter");
  await expect(panel.getByText("Active frame: Before training — saved step 0")).toBeVisible();
  await page.getByRole("button", { name: "Protect these saved steps", exact: true }).press("Enter");
  await protectedAs(page, "3 saved steps protected while this tab is active.");
  expect(receipts.map(({ step, format }) => [step, format])).toEqual([[0, "checkpoint"], [3, "checkpoint"], [2, "snapshot"]]);
  expect(receipts.every(source => /^[a-f0-9]{64}$/.test(source.expected_revision))).toBe(true);
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.getByRole("region", { name: "Saved step protection" }).screenshot({ path: info.outputPath("saved-step-protection.png") });

  const second = await context.newPage();
  watch(second);
  await second.goto(`/microscope?run=${run}&step=1`);
  await second.bringToFront();
  await second.getByRole("button", { name: "Protect these saved steps", exact: true }).press("Enter");
  await protectedAs(second, "1 saved step protected while this tab is active.");
  expect(new Set(tabTokens).size).toBe(2);
  expect(receipts.at(-1)).toMatchObject({ step: 1, format: "snapshot" });
  const limit = { version: 1, mode: "limit_bytes", limit_bytes: 1, keep_initial: true, keep_final: true };
  const proposed = async () => {
    const response = await request.post(runPath + "/retention/preview", { data: { policy: limit } });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  expect((await proposed()).entries.filter((row: { protected: string[] }) =>
    row.protected.includes("browser"))).toHaveLength(4);
  await second.getByRole("button", { name: "Release protection", exact: true }).press("Enter");
  expect((await proposed()).entries.find((row: { step: number }) => row.step === 1).would_remove).toBe(true);

  await second.setViewportSize({ width: 390, height: 844 });
  // Wider text than this machine's font, so the panel's 390 px checks hold with any system font.
  await widenText(second);
  await second.goto("/storage");
  const row = second.getByRole("group", { name: "GPT run", exact: true }).filter({ hasText: run });
  await row.getByRole("button", { name: "Preview saved files" }).press("Enter");
  const preview = row.getByRole("region", { name: "Saved files and their limit", exact: true });
  const directory = join(root, "runs", run);
  const size = (format: string, step: number) => statSync(join(directory, `${format}s`, `step_${step}.pt`)).size;
  const total = size("checkpoint", 0) + size("checkpoint", 3) + size("snapshot", 1) + size("snapshot", 2);
  await expect(preview.getByText(`${total.toLocaleString("en-GB")} bytes measured in 4 saved files.`)).toBeVisible();
  await expect(preview.getByText(/Protected by a browser tab/).first()).toBeVisible();
  const field = preview.getByRole("textbox", { name: "Proposed limit in bytes", exact: true });
  // A limit that cannot be used says why, read with the field.
  await field.fill("1,000,000");
  await expect(field).toHaveAttribute("aria-invalid", "true");
  await expect(field).toHaveAccessibleDescription(/Type a whole number of bytes above zero, in digits only/);
  await expect(preview.getByRole("button", { name: "Preview this limit", exact: true })).toBeDisabled();
  await field.fill("1");
  await expect(field).not.toHaveAttribute("aria-invalid");
  await preview.getByRole("button", { name: "Preview this limit", exact: true }).press("Enter");
  await expect(preview.getByRole("img", { name: /Snapshot at step 1, [0-9,]+ bytes, remove/ })).toBeVisible();
  await expect.poll(() => second.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  // At 390 px each saved file is one block: the table does not scroll sideways and every reason is on screen.
  const table = preview.getByRole("region", { name: "Saved files", exact: true });
  expect(await table.evaluate(box => box.scrollWidth <= box.clientWidth + 1)).toBe(true);
  for (const why of await table.locator("td[data-label='Why']").all()) {
    const edge = await why.boundingBox();
    expect(edge!.x + edge!.width).toBeLessThanOrEqual(390);
  }
  await preview.screenshot({ path: info.outputPath("saved-file-preview.png") });
  expect(existsSync(join(directory, "checkpoint-retention.json"))).toBe(false);
  expect(size("snapshot", 1) + size("snapshot", 2) + size("checkpoint", 0) + size("checkpoint", 3)).toBe(total);

  // A finished run keeps its full checkpoints: only snapshots can go, and the screen says so.
  await expect(preview.getByText(/This run is finished, so all of its full checkpoints are kept/)).toBeVisible();
  await preview.getByRole("button", { name: "Review removal", exact: true }).press("Enter");
  const question = preview.getByRole("heading", { name: /^Remove \d+ files?, [0-9,]+ bytes\?$/ });
  await expect(question).toBeFocused();
  const named = await preview.getByRole("group", { name: await question.textContent() ?? "" }).getByRole("listitem").allTextContents();
  expect(named.every(text => text.startsWith("Snapshot at step"))).toBe(true);
  await preview.screenshot({ path: info.outputPath("saved-file-confirmation.png") });
  const snapshots = named.map(text => Number(text.match(/step (\d+)/)![1]));
  const expectedBytes = snapshots.reduce((sum, step) => sum + size("snapshot", step), 0);
  await preview.getByRole("button", { name: "Confirm and apply", exact: true }).press("Enter");
  await expect(preview.getByRole("heading", { name: `Removed ${snapshots.length} ${snapshots.length === 1 ? "file" : "files"}, ${expectedBytes.toLocaleString("en-GB")} bytes` })).toBeFocused();
  // The result lists the removed files in the same step order as the question.
  const removedHeading = `Removed ${snapshots.length} ${snapshots.length === 1 ? "file" : "files"}, ${expectedBytes.toLocaleString("en-GB")} bytes`;
  const listed = await preview.getByRole("group", { name: removedHeading }).getByRole("listitem").allTextContents();
  expect(listed.map(text => text.split(" · ")[0])).toEqual(named.map(text => text.split(" · ")[0]));
  // Exactly the named files are gone; the full checkpoints are untouched.
  for (const step of snapshots) expect(existsSync(join(directory, "snapshots", `step_${step}.pt`))).toBe(false);
  expect(existsSync(join(directory, "checkpoints", "step_0.pt")) && existsSync(join(directory, "checkpoints", "step_3.pt"))).toBe(true);
  expect(existsSync(join(directory, "checkpoint-retention.json"))).toBe(true);
  await expect.poll(() => second.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await preview.screenshot({ path: info.outputPath("saved-file-result.png") });
  await preview.getByRole("button", { name: "Close saved-file preview" }).press("Enter");
  await expect(row.getByRole("button", { name: "Preview saved files" })).toBeFocused();
  expect(errors).toEqual([]);
});
