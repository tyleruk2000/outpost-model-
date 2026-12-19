import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, readFile, readdir } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { expect, test } from "@playwright/test";
import { deleteThroughPreview } from "./shared-deletion";

// The placement record stores nanosecond timestamps. Prepare the three
// interrupted states with Python integers so the fixture preserves them exactly.
const prepare = `
import json, sys
from pathlib import Path
journal, weights, action = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
record = json.loads(journal.read_bytes())
path = next(weights.rglob("step_2.pt"))
temp = path.with_name(".save-" + "e"*32 + ".tmp")
if action == "delete":
    record["pending"] = {"op": "delete", "kind": "checkpoints", "name": path.name,
                         "version": record["files"]["checkpoints"][path.name]}
else:
    temp.write_bytes(path.read_bytes())
    st = temp.stat()
    if action == "staging":
        record["staging"] = {"temporary": temp.name, "kind": "checkpoints", "identity": [st.st_dev, st.st_ino]}
    else:
        record["pending"] = {"op": "publish", "kind": "checkpoints", "name": "step_3.pt", "temporary": temp.name,
                             "version": [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]}
journal.write_text(json.dumps(record))
`;

async function fileInventory(root: string): Promise<Record<string, string>> {
  const entries = await readdir(root, { recursive: true, withFileTypes: true });
  const inventory: Record<string, string> = {};
  for (const entry of entries.filter(item => item.isFile())) {
    const path = join(entry.parentPath, entry.name);
    inventory[path] = createHash("sha256").update(await readFile(path)).digest("hex");
  }
  return inventory;
}

test("opening the lesson preserves pending weights and shows a 256-byte token at phone width", async ({ page, request }, info) => {
  const data = process.env.MODELLAB_E2E_DATA!;
  expect(basename(data)).toMatch(/^modellab-e2e-/);
  const weights = info.outputPath("fixture-weights");
  await mkdir(weights, { recursive: true });
  const post = async (url: string, body: unknown) => {
    const response = await request.post(url, { data: body });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  const get = async (url: string) => (await request.get(url)).json();
  const piece = "a".repeat(256);
  const dataset = await post("/api/datasets", { name: "Long BPE token", sources: [{ type: "text", title: "Repeated letters", text: piece.repeat(256) }] });
  await expect.poll(async () => (await get("/api/datasets/" + dataset.id)).status).toBe("ready");
  const tokeniser = await post("/api/tokenisers", { type: "bpe", dataset_id: dataset.id, vocab_size: 264 });
  await expect.poll(async () => (await get("/api/tokenisers/" + tokeniser.id)).status).toBe("ready");
  const inputs = { dataset_id: dataset.id, tokeniser_id: tokeniser.id };
  const started = await post("/api/ngram/fit", { ...inputs, order: 2 });
  const job = "/api/ngram/jobs/" + started.job_id;
  await expect.poll(async () => (await get(job)).state).toBe("completed");
  const { model_id } = (await get(job)).result;
  const location = await post("/api/storage/locations", { name: "Temporary checkpoint drive", path: weights });
  const run = await post("/api/runs", { kind: "gpt", config: {
    ...inputs, checkpoint_location_id: location.id, n_layer: 2, n_head: 2, n_embd: 64, block_size: 8,
    steps: 2, warmup_steps: 1, batch_size: 2, eval_interval: 2, checkpoint_interval: 2, device: "cpu",
    dropout: 0, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, seed: 0, sampling: "random", snapshot_interval: 0, sample_prompt: "\n",
  } });
  await expect.poll(async () => (await get("/api/runs/" + run.id)).status).toBe("finished");
  const journal = join(data, "runs", run.id, "placed-weights.json");
  const reads: string[] = [];
  page.on("request", r => { if (new URL(r.url()).pathname === "/api/runs") reads.push(new URL(r.url()).search); });
  await page.setViewportSize({ width: 390, height: 844 });
  // Stage first, delete last so ordinary recovery can reuse the original step.
  for (const action of ["staging", "publish", "delete"]) {
    execFileSync(resolve("../server/.venv/bin/python"), ["-c", prepare, journal, weights, action]);
    const before = await readFile(journal);
    const files = await fileInventory(weights);
    await page.goto("/ngram/" + model_id);
    await page.getByText("Unavailable GPT runs", { exact: true }).press("Enter");
    await expect(page.getByText(/Pending saved-weight operation/)).toBeVisible();
    expect(await readFile(journal)).toEqual(before);
    expect(await fileInventory(weights)).toEqual(files);
    expect(reads.length).toBeGreaterThan(0);
    expect(reads.every(query => query === "?read_only=true")).toBe(true);
    // Ordinary Runs intentionally settles the pending operation.
    await get("/api/runs");
    expect(await readFile(journal)).not.toEqual(before);
  }
  await page.getByLabel("Prompt", { exact: true }).fill(piece);
  await page.getByRole("button", { name: "Inspect counts", exact: true }).press("Enter");
  const tokens = page.getByRole("list", { name: "Submitted tokens" });
  await expect(tokens.locator(".token__text")).toHaveText(piece);
  const rows = page.getByRole("list", { name: "Fitted next-token probabilities" }).getByRole("listitem");
  await expect(rows.first()).toContainText(piece + " · ID 263 · count ");
  const sizes = await rows.evaluateAll(items => items.map(item => {
    const label = item.querySelector(".bar-list__label") as HTMLElement;
    return { text: label.textContent, fits: label.scrollWidth <= label.clientWidth + 1 && label.scrollHeight <= label.clientHeight + 1 };
  }));
  expect(sizes.every(label => label.fits && / · ID \d+ · count \d+/.test(label.text ?? ""))).toBe(true);
  expect(await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth))).toBe(390);
  await tokens.locator(".token").focus();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.close();
  const removals = [() => deleteThroughPreview(request, "ngram-model", model_id), () => deleteThroughPreview(request, "run", run.id),
    () => deleteThroughPreview(request, "tokeniser", tokeniser.id), () => deleteThroughPreview(request, "dataset", dataset.id),
    () => request.delete("/api/storage/locations/" + location.id)];
  for (const remove of removals) {
    const response = await remove();
    expect(response.ok(), await response.text()).toBeTruthy();
  }
});
