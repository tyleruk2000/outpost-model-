import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { PromptObservation, MatchedScore } from "../web/src/features/microscope/prompt/promptApi";
import type { TensorWindow } from "../web/src/features/microscope/tensors/tensorApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const draft = Array.from({ length: 35 }, (_, i) =>
  `Tide entry ${i}. Three red boats turn slowly. The bell rings before the water rises.\n`).join("");

async function makeInputs(request: APIRequestContext) {
  const source = await request.post("/api/datasets", { data: {
    private: true, name: "Authored tide comparison notes",
    sources: [{ type: "text", title: "Tide diary", text: draft }],
  } });
  expect(source.ok(), await source.text()).toBeTruthy();
  const dataset: DatasetInfo = await source.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  async function fit(type: "char" | "bpe") {
    const created = await request.post("/api/tokenisers", { data: {
      dataset_id: dataset.id, type, ...(type === "bpe" ? { vocab_size: 264 } : {}),
    } });
    expect(created.ok(), await created.text()).toBeTruthy();
    const tokeniser: TokeniserInfo = await created.json();
    await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
    return tokeniser.id;
  }
  return { dataset_id: dataset.id, fitted: await fit("char"), unlike: await fit("bpe") };
}

async function runToSave(request: APIRequestContext, kind: string, config: Record<string, unknown>) {
  const started = await request.post("/api/runs", { data: { kind, config } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const { id } = await started.json() as RunInfo;
  await expect.poll(async () => (await (await request.get(`/api/runs/${id}`)).json()).status, { timeout: 35_000 }).toBe("finished");
  return (await (await request.get(`/api/runs/${id}`)).json()) as RunInfo;
}

function train(request: APIRequestContext, dataset_id: string, tokeniser_id: string, seed: number, unlike = false) {
  return runToSave(request, "gpt", {
    dataset_id, tokeniser_id, device: "cpu", n_layer: unlike ? 3 : 2, n_head: 2, n_embd: unlike ? 48 : 32,
    block_size: unlike ? 12 : 32, seed, dropout: 0.15, use_layer_norm: true, batch_size: 2, steps: 3, checkpoint_interval: 3, snapshot_interval: 2,
    eval_interval: 3, save_initial: true, learning_rate: 0.003, weight_decay: 0.1,
    warmup_steps: 0, grad_clip: 1, sampling: "random", sample_prompt: "Three red boats",
  });
}

function checkpoint(data: string, run: RunInfo, step: number) {
  return resolve(data, "runs", run.id, "checkpoints", `step_${step}.pt`);
}

function fingerprint(path: string) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

async function readPair(page: Page, a: RunInfo, b: RunInfo, first = "0") {
  await page.goto(`/runs/compare?ids=${a.id},${b.id}`);
  const group = page.getByRole("region", { name: "Compare saved models" });
  const left = group.getByRole("region", { name: "Model A" });
  const right = group.getByRole("region", { name: "Model B" });
  await left.getByRole("combobox", { name: "Saved step for A" }).selectOption(first);
  await left.getByRole("checkbox", { name: "Use this private model" }).press("Space");
  const verify = group.getByRole("button", { name: "Verify saved GPT models", exact: true });
  await expect(verify).toBeDisabled();
  await right.getByRole("checkbox", { name: "Use this private model" }).press("Space");
  await verify.press("Enter");
  await expect(group.getByRole("region", { name: "Compare responses to one input" })).toBeVisible();
  return { group, left, right };
}

test("compares real saved GPTs and keeps validation and unrelated tasks honest", async ({ page, request, baseURL }, info) => {
  test.setTimeout(120_000);
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const { dataset_id, fitted, unlike } = await makeInputs(request);
  const a = await train(request, dataset_id, fitted, 11);
  const b = await train(request, dataset_id, fitted, 21);
  const c = await train(request, dataset_id, unlike, 41, true);
  expect(a.checkpoints).toEqual([0, 3]);
  const files = [checkpoint(data, a, 0), checkpoint(data, a, 3), checkpoint(data, b, 3), checkpoint(data, c, 3)];
  const before = files.map(fingerprint);
  const numerical: string[] = [];
  const faults: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => new URL(route.request().url()).origin === origin
    ? route.fallback() : route.abort("blockedbyclient"));
  page.on("request", outgoing => {
    const name = new URL(outgoing.url()).pathname;
    if (outgoing.method() === "POST" && /^\/api\/(model-prompt|model-tensors)\//.test(name)) numerical.push(name);
  });
  page.on("pageerror", error => faults.push(error.message));
  page.on("console", line => { if (line.type() === "error" || line.type() === "warning") faults.push(line.text()); });
  await page.setViewportSize({ width: 1440, height: 1060 });
  await page.emulateMedia({ reducedMotion: "reduce" });

  await page.goto(`/microscope?run=${a.id}&step=3`);
  await page.getByRole("checkbox", { name: "Use this private model" }).press("Space");
  await page.getByRole("link", { name: "Compare starting weights with step 3" }).press("Enter");
  await expect(page).toHaveURL(new RegExp(`run=${a.id}&step=0&compare=3&view=tensors`));
  const weightRead = page.waitForResponse(response => response.url().endsWith("/api/model-tensors/window"));
  await page.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  const pairedWeights = await weightRead;
  expect(pairedWeights.ok(), await pairedWeights.text()).toBeTruthy();
  const window: TensorWindow = await pairedWeights.json();
  expect(window.primary.source.step).toBe(0);
  expect(window.comparison!.source.step).toBe(3);
  for (const [index, difference] of window.difference!.values.entries())
    expect(difference).toBeCloseTo(Number(window.comparison!.values[index]) - Number(window.primary.values[index]), 12);
  numerical.length = 0;

  const { group, left, right } = await readPair(page, a, b);
  expect(numerical).toEqual([]);
  await expect(left.getByText("2 layers · 2 heads per layer · width 32")).toBeVisible();
  await expect(right.getByText("2 layers · 2 heads per layer · width 32")).toBeVisible();
  const prompt = group.getByRole("region", { name: "Compare responses to one input" });
  await prompt.getByRole("textbox", { name: "Text for both models" }).fill("Three red boats");
  expect(numerical).toEqual([]);
  const responses: PromptObservation[] = [];
  const remember = async (r: import("@playwright/test").Response) => {
    if (r.url().endsWith("/api/model-prompt/observe") && r.ok()) responses.push(await r.json());
  };
  page.on("response", remember);
  await prompt.getByRole("button", { name: "Compare this input", exact: true }).press("Enter");
  const table = prompt.getByRole("table", { name: "Chances for the same vocabulary IDs" });
  await expect(table).toBeVisible();
  await expect.poll(() => responses.length).toBe(2);
  page.off("response", remember);
  expect(responses[0]!.input.ids).toEqual(responses[1]!.input.ids);
  expect(responses.map(receipt => receipt.primary.source.run_id)).toEqual([a.id, b.id]);
  expect(numerical).toEqual(["/api/model-prompt/observe", "/api/model-prompt/observe"]);

  await group.getByText("Compare saved arrays and their distributions", { exact: true }).press("Enter");
  const arrayA = group.getByRole("region", { name: "Saved arrays for A" });
  const arrayB = group.getByRole("region", { name: "Saved arrays for B" });
  expect(numerical).toHaveLength(2);
  await arrayA.getByRole("button", { name: "Read array catalogue for A" }).press("Enter");
  await expect(arrayA.getByRole("button", { name: "Show values", exact: true })).toBeVisible();
  await arrayB.getByRole("button", { name: "Read array catalogue for B" }).press("Enter");
  await expect(arrayB.getByRole("button", { name: "Show values", exact: true })).toBeVisible();
  expect(numerical.slice(2)).toEqual(["/api/model-tensors/catalogue", "/api/model-tensors/catalogue"]);
  await arrayA.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  await expect(arrayA.getByText("Exact window values", { exact: true })).toBeVisible();
  await expect(group.getByText("Difference · B − A", { exact: true })).toHaveCount(0);

  const validation = group.getByRole("region", { name: "Check the same held-back targets" });
  await validation.getByRole("spinbutton", { name: "Maximum preceding pieces" }).fill("4");
  await validation.getByRole("spinbutton", { name: "Maximum held-back targets" }).fill("6");
  const scored = page.waitForResponse(response => response.url().endsWith("/api/model-prompt/score-matched"));
  await validation.getByRole("button", { name: "Score the matched validation prefix", exact: true }).press("Enter");
  const scoredResponse = await scored;
  expect(scoredResponse.ok(), await scoredResponse.text()).toBeTruthy();
  const score: MatchedScore = await scoredResponse.json();
  expect(score.population).toMatchObject({ split: "validation", targets: 6, max_history: 4 });
  expect(score.primary.source).toMatchObject({ run_id: a.id, step: 0, format: "checkpoint" });
  expect(score.comparison.source).toMatchObject({ run_id: b.id, step: 3, format: "checkpoint" });
  const native: number[][] = JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "import json, os, sys, torch",
    "sys.path.insert(0, os.path.abspath('../server'))",
    "from modellab.model.gpt import GPT",
    "from modellab.training.loop import model_config",
    "torch.set_num_threads(1)",
    "ids = json.loads(sys.argv[3])",
    "result = []",
    "with torch.inference_mode():",
    "    for path in sys.argv[1:3]:",
    "        saved = torch.load(path, map_location='cpu', weights_only=True)",
    "        model = GPT(model_config(saved['config'], saved['config']['vocab_size'])).eval()",
    "        model.load_state_dict(saved['model'])",
    "        result.append([-model(torch.tensor([ids[max(0,i-4):i]]))[0][0,-1].double().log_softmax(dim=-1)[ids[i]].item() for i in range(1,len(ids))])",
    "print(json.dumps(result))",
  ].join("\n"), files[0]!, files[2]!, JSON.stringify(score.prefix.map(piece => piece.id))], { encoding: "utf8" }));
  for (const [index, row] of score.examples.entries()) {
    expect(row.primary_loss).toBeCloseTo(native[0]![index]!, 6);
    expect(row.comparison_loss).toBeCloseTo(native[1]![index]!, 6);
  }
  await expect(validation.getByRole("region", { name: "Validation score A" })).toBeVisible();
  await validation.getByRole("combobox", { name: "Validation target" }).selectOption("5");
  await expect(validation.getByText(/Target 5 · 4 preceding pieces/)).toBeVisible();
  for (const side of ["A", "B"] as const) {
    const flow = validation.getByRole("figure", { name: `Follow target 5 through model ${side}` });
    await expect(flow).toBeVisible();
    const loss = side === "A" ? score.examples[4]!.primary_loss : score.examples[4]!.comparison_loss;
    await expect(flow.getByText(`${Number(loss.toPrecision(6))} nats`, { exact: true })).toBeVisible();
    await expect(flow.getByText("4 earlier pieces go into this model.", { exact: true })).toBeVisible();
  }
  await validation.getByText("Exact losses and source record", { exact: true }).press("Enter");
  await expect(validation.getByRole("table", { name: "Exact validation target losses" })).toBeVisible();
  await validation.screenshot({ path: info.outputPath("matched-held-back-comparison.png"), animations: "disabled",
    style: ".shell__header { position: static !important; visibility: hidden !important; }" });
  for (const appearance of ["Light", "Dark"]) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: appearance }).press("Enter");
    const layout = await page.evaluate(() => {
      const width = document.documentElement.scrollWidth;
      const overflow = width <= 390 ? [] : Array.from(document.querySelectorAll("main *"))
        .filter(node => node.getBoundingClientRect().right > 391 && node.clientWidth > 0)
        .slice(0, 8).map(node => [node.tagName, node.getAttribute("class"), Math.round(node.getBoundingClientRect().right)]);
      return { width, overflow };
    });
    expect(layout.width, JSON.stringify(layout.overflow)).toBeLessThanOrEqual(390);
  }

  await page.setViewportSize({ width: 1440, height: 1060 });
  const different = await readPair(page, a, c, "3");
  await expect(different.right.getByText("3 layers · 2 heads per layer · width 48")).toBeVisible();
  const independent = different.group.getByRole("region", { name: "Compare responses to one input" });
  await independent.getByRole("textbox", { name: "Text for both models" }).fill("boats");
  await independent.getByRole("button", { name: "Compare this input", exact: true }).press("Enter");
  await expect(independent.getByText(/Each vocabulary defines its own token IDs/)).toBeVisible();
  await expect(independent.getByRole("table", { name: "Chances for the same vocabulary IDs" })).toHaveCount(0);
  await expect(different.group.getByText(/Use each model’s own validation evidence/)).toBeVisible();
  const bundled = await request.post("/api/embeddings/bundles/authored");
  expect(bundled.ok(), await bundled.text()).toBeTruthy();
  const encoder = await runToSave(request, "embedding", { pair_bundle_id: (await bundled.json()).bundle_id,
    steps: 1, checkpoint_interval: 1, batch_queries: 3 });
  await page.goto(`/runs/compare?ids=${a.id},${encoder.id}`);
  await expect(page.getByText(/Ranks passages for a question/)).toBeVisible();
  await expect(page.getByText(/Predicts the next token/)).toBeVisible();
  await expect(page.getByRole("link", { name: /Evaluate this encoder/ })).toHaveAttribute("href", `/embeddings/evaluate?run=${encoder.id}&step=1`);
  await expect(page.getByRole("region", { name: "Loss" })).toHaveCount(0);
  expect(files.map(fingerprint)).toEqual(before);
  expect(faults).toEqual([]);
  writeFileSync(info.outputPath("saved-comparison-proof.json"), JSON.stringify({ window, responses, score, native, numerical, before }, null, 2) + "\n");
});
