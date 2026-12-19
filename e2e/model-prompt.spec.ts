import { execFileSync } from "node:child_process";
import { unlinkSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type Locator, type Page, type TestInfo } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { PromptGeneration, PromptObservation } from "../web/src/features/microscope/prompt/promptApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

interface Native {
  ids: number[];
  saved: Record<string, { logits: number[]; probs: number[]; weights: number[][]; gelu: number[]; token: number[] }>;
  greedy: number[];
}

function nativeValues(run: string, text: string): Native {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  return JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "import json, sys, torch",
    "from pathlib import Path",
    "from modellab.model.gpt import GPT",
    "from modellab.training.loop import model_config",
    "from modellab.ngram.store import checked_tokeniser",
    "torch.set_num_threads(1)",
    "root = Path(sys.argv[1]) / 'runs' / sys.argv[2]",
    "report = {'saved': {}}",
    "for step, name in ((0, 'checkpoints'), (2, 'snapshots')):",
    "    saved = torch.load(root / name / f'step_{step}.pt', weights_only=True, map_location='cpu')",
    "    config = saved['config']",
    "    model = GPT(model_config(config, config['vocab_size'])).eval()",
    "    model.load_state_dict(saved['model'])",
    "    ids = checked_tokeniser(saved['tokeniser_bytes']).encode(sys.argv[3])",
    "    report['ids'] = ids",
    "    evidence = {}",
    "    def remember(name, tensor): evidence[name] = tensor.tolist()",
    "    block = model.blocks[1]",
    "    hooks = [block.attn.register_forward_hook(lambda m, ins, out: remember('weights', out[1][0, 1])),",
    "             block.mlp.proj.register_forward_pre_hook(lambda m, args: remember('gelu', args[0][0, 4])),",
    "             model.tok_emb.register_forward_hook(lambda m, ins, out: remember('token', out[0, 4]))]",
    "    with torch.inference_mode():",
    "        scores = model(torch.tensor([ids]))[0][0, 4]",
    "        evidence['logits'] = scores.tolist()",
    "        evidence['probs'] = scores.softmax(dim=-1).tolist()",
    "    for hook in hooks: hook.remove()",
    "    report['saved'][step] = evidence",
    "    if step == 0:",
    "        with torch.inference_mode():",
    "            sequence = ids[:]",
    "            for index in range(6):",
    "                scored = model(torch.tensor([sequence[-config['block_size']:]]))[0][0, -1]",
    "                sequence.append(int(scored.argmax()))",
    "            report['greedy'] = sequence[len(ids):]",
    "print(json.dumps(report, allow_nan=False))",
  ].join("\n"), data, run, text], { encoding: "utf8" })) as Native;
}

async function layouts(page: Page, evidence: Locator, info: TestInfo, name: string) {
  for (const [width, height, theme] of [[1440, 1000, "light"], [1440, 1000, "dark"], [390, 844, "dark"], [390, 844, "light"]] as const) {
    await page.setViewportSize({ width, height });
    await page.evaluate(theme => {
      document.documentElement.setAttribute("data-theme", theme);
      return new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
    }, theme);
    await expect(evidence).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth), `${name} ${width} ${theme}`).toBe(width);
    const tightLabels = await evidence.locator(".heatmap__legend--steps").evaluateAll(legends => legends.flatMap(legend => {
      const labels = [...legend.querySelectorAll(".heatmap__step-label")];
      return labels.slice(1).filter((label, index) => {
        const before = labels[index]!.getBoundingClientRect();
        const next = label.getBoundingClientRect();
        return Math.abs(next.top - before.top) < 1 && next.left - before.right < 4;
      }).map(label => label.textContent);
    }));
    expect(tightLabels, `${name} legend at ${width} ${theme}`).toEqual([]);
    await evidence.screenshot({
      path: info.outputPath(`prompt-${name}-${width}-${theme}.png`), animations: "disabled",
      style: ".shell__header { position: static !important; visibility: hidden !important; }",
    });
  }
}

test("follows actual prompt predictions, attention and activations, then explicitly generates from verified IDs", async ({ page, request, context, baseURL }, info) => {
  const origin = new URL(baseURL!).origin;
  const calls: string[] = [];
  const problems: string[] = [];
  const expectedStaleConsole: string[] = [];
  let checkingDeletedSave = false;
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === origin) return route.fallback();
    problems.push(`Outside the lab: ${url.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", message => {
    if (!["error", "warning"].includes(message.type())) return;
    if (checkingDeletedSave && message.location().url.endsWith("/api/model-prompt/generate") &&
        message.text().includes("409 (Conflict)")) expectedStaleConsole.push(message.text());
    else problems.push(message.text());
  });
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (path.startsWith("/api/model-prompt/")) calls.push(path);
  });

  const corpus = Array.from({ length: 28 }, (_, index) =>
    `Estuary reading ${index}. Green reeds bend in the wind. A brass gauge marks high water.`).join("\n");
  const saved = await request.post("/api/datasets", { data: { name: "Authored private prompt notes", private: true,
    sources: [{ type: "text", title: "Estuary exercise", text: corpus }] } });
  expect(saved.ok(), await saved.text()).toBeTruthy();
  const dataset: DatasetInfo = await saved.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 2, n_head: 2, n_embd: 32, block_size: 16,
    batch_size: 2, dropout: 0.25, steps: 3, checkpoint_interval: 3, snapshot_interval: 2, eval_interval: 3,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 0.07, sampling: "random", sample_prompt: "Estuary",
    warmup_steps: 2, seed: 71, save_initial: true,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  const text = "Estuary reading";
  const native = nativeValues(run.id, text);

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/microscope?run=${run.id}&step=0&compare=2&panel=predictions`);
  const consent = page.getByRole("checkbox", { name: "Use this private model" });
  await expect(page.getByRole("link", { name: "Follow a prediction from your text" })).toHaveCount(0);
  await consent.press("Space");
  await page.getByRole("link", { name: "Follow a prediction from your text" }).press("Enter");
  const panel = page.getByRole("region", { name: "Follow an actual prediction" });
  const input = panel.getByRole("textbox", { name: "Text for the model" });
  await expect(input).toBeVisible();
  const help = panel.getByText("How the model reads the tokens", { exact: true });
  await help.press("Enter");
  await expect(panel.getByRole("link", { name: "Follow a prediction in the guide" })).toHaveAttribute("href", "/guides/follow-a-prediction");
  await help.press("Enter");
  expect(calls).toEqual([]);
  await input.fill(text);
  await panel.getByRole("spinbutton", { name: "Token position" }).fill("4");
  const observe = async (): Promise<PromptObservation> => {
    const pending = page.waitForResponse(response => response.url().endsWith("/api/model-prompt/observe"));
    await panel.getByRole("button", { name: "Follow the input", exact: true }).press("Enter");
    const response = await pending;
    expect(response.ok(), await response.text()).toBeTruthy();
    expect(response.headers()["cache-control"]).toBe("no-store");
    return await response.json() as PromptObservation;
  };

  const prediction = await observe();
  expect(prediction.input.ids).toEqual(native.ids);
  expect(prediction.primary.source.step).toBe(0);
  expect(prediction.comparison?.source.step).toBe(2);
  expect(prediction.comparison?.source.format).toBe("snapshot");
  for (const [i, arm] of [prediction.primary, prediction.comparison!].entries()) {
    expect(arm.evidence.kind).toBe("prediction");
    if (arm.evidence.kind !== "prediction") throw new Error("Expected prediction evidence");
    const expected = native.saved[i === 0 ? "0" : "2"]!;
    expect(arm.embedding.token).toEqual(expected.token);
    expect(arm.evidence.logits).toEqual(expected.logits);
    expect(arm.evidence.probabilities).toEqual(expected.probs);
  }
  const firstId = prediction.candidates!.ids[0]!;
  await expect(panel.getByRole("meter", { name: `B probability for ID ${firstId}`, exact: true }))
    .toHaveAttribute("value", String(native.saved["2"]!.probs[firstId]));
  await expect(panel.getByRole("button", { name: "Generate tokens", exact: true })).toHaveCount(0);
  const predictions = panel.getByRole("region", { name: "Scores and chances" });
  const rawScores = predictions.getByText("Read all vocabulary scores and chances", { exact: true });
  await rawScores.press("Enter");
  const vocabulary = predictions.getByRole("table", { name: "Complete vocabulary scores and probabilities" });
  await expect(vocabulary.getByRole("row").nth(1).getByRole("cell").first()).toHaveText(String(native.saved["0"]!.logits[0]));
  await rawScores.press("Enter");
  await layouts(page, predictions, info, "predictions");

  await panel.getByRole("combobox", { name: "What to inspect" }).selectOption("attention");
  await panel.getByRole("spinbutton", { name: "Layer index" }).fill("1");
  await panel.getByRole("spinbutton", { name: "Head index" }).fill("1");
  const attention = await observe();
  for (const [i, arm] of [attention.primary, attention.comparison!].entries()) {
    if (arm.evidence.kind !== "attention") throw new Error("Expected attention evidence");
    expect(arm.evidence.weights).toEqual(native.saved[i === 0 ? "0" : "2"]!.weights);
    expect(arm.evidence.visible_counts).toEqual(native.ids.map((_, index) => index + 1));
  }
  const attentionPanel = panel.getByRole("region", { name: "Attention weights" });
  const matrix = attentionPanel.getByRole("group", { name: /A attention weights/ });
  await matrix.press("Home");
  await matrix.press("ArrowRight");
  await matrix.press("Enter");
  await expect(matrix).toBeFocused();
  const firstArm = attentionPanel.locator(".prompt-arm").first();
  await expect(firstArm.getByRole("img", { name: /Colour scale/ }))
    .toHaveAccessibleName(/up to 1.6%.*up to 100%/);
  const status = firstArm.getByRole("status");
  const piece = (position: number) => `${text[position]}, ID ${native.ids[position]}`;
  await expect(status).toHaveText(`Query 4 · ${piece(4)}. Key 1 · ${piece(1)}. Weight ${native.saved["0"]!.weights[4]![1]}`);
  await expect(matrix).toHaveAccessibleDescription(new RegExp(`Position 4: ${piece(4)}.*Position 1: ${piece(1)}`));
  const aRow = native.saved["0"]!.weights[4]!;
  const key = aRow.slice(0, 5).map((_, index) => index).sort((a, b) => aRow[b]! - aRow[a]! || a - b)[0]!;
  const connection = firstArm.getByRole("button", { name: `Key position ${key}: ${piece(key)}, weight ${aRow[key]}`, exact: true });
  await connection.press("Enter");
  await expect(connection).toBeFocused();
  await expect(status).toHaveText(`Query 4 · ${piece(4)}. Key ${key} · ${piece(key)}. Weight ${aRow[key]}`);
  await firstArm.getByText("Read the exact attention row", { exact: true }).press("Enter");
  const row = firstArm.getByRole("table", { name: "A exact attention row for query 4" });
  const rowCells = row.getByRole("row").nth(key + 1).getByRole("cell");
  await expect(rowCells).toHaveText([text[key]!, String(native.ids[key]), String(aRow[key]), "Visible"]);
  await firstArm.getByText("Read the exact attention row", { exact: true }).press("Enter");
  expect(calls).toEqual(["/api/model-prompt/observe", "/api/model-prompt/observe"]);
  await layouts(page, attentionPanel, info, "attention");

  await panel.getByRole("combobox", { name: "What to inspect" }).selectOption("activations");
  const activations = await observe();
  if (activations.primary.evidence.kind !== "activations" || activations.comparison?.evidence.kind !== "activations") {
    throw new Error("Expected paired activation evidence");
  }
  expect(activations.primary.evidence.sites.after_gelu!.values).toEqual(native.saved["0"]!.gelu);
  expect(activations.comparison.evidence.sites.after_gelu!.values).toEqual(native.saved["2"]!.gelu);
  await panel.getByRole("combobox", { name: "Activation site" }).selectOption({ label: "MLP after GELU" });
  const sites = panel.getByRole("region", { name: "Follow the selected token through the blocks" });
  await expect(sites.getByRole("img", { name: "A · MLP after GELU distribution of shown features" })).toBeVisible();
  const aSite = sites.locator(".prompt-arm").first();
  const rawFeatures = aSite.getByText("Read exact feature values", { exact: true });
  await rawFeatures.press("Enter");
  await expect(aSite.getByRole("table", { name: "A · MLP after GELU exact features" })
    .getByRole("row").nth(1).getByRole("cell")).toHaveText(String(native.saved["0"]!.gelu[0]));
  await rawFeatures.press("Enter");
  await layouts(page, sites, info, "activations");

  await page.getByRole("combobox", { name: "Compare with" }).selectOption("");
  // Clearing the comparison keeps the typed prompt (MicroscopeScreen carryPrompt).
  await expect(input).toHaveValue(text);
  // The other choices are kept too: go back to the next-token reading at the last token.
  await panel.getByRole("combobox", { name: "What to inspect" }).selectOption({ label: "Next-token prediction" });
  await panel.getByRole("spinbutton", { name: "Token position" }).fill("");
  await input.fill(text);
  const single = await observe();
  await panel.getByRole("spinbutton", { name: "Tokens to generate" }).fill("3");
  const generate = async (button: string): Promise<PromptGeneration> => {
    const pending = page.waitForResponse(response => response.url().endsWith("/api/model-prompt/generate"));
    await panel.getByRole("button", { name: button, exact: true }).press("Enter");
    const response = await pending;
    expect(response.ok(), await response.text()).toBeTruthy();
    return await response.json() as PromptGeneration;
  };
  const generated = await generate("Generate tokens");
  expect(generated.steps.map(step => step.token.id)).toEqual(native.greedy.slice(0, 3));
  expect(generated.steps.map(step => step.first)).toEqual([0, 0, 1]);
  await expect(panel.getByText("Choice 3 read 16 tokens from positions 1–16.", { exact: false })).toBeVisible();
  await expect(panel.getByText("Tokens actually generated", { exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  const continued = await generate("Continue from these tokens");
  expect(continued.input.ids).toEqual(generated.accumulated_ids.slice(-16));
  expect(continued.input.first).toBe(2);
  expect(continued.steps.map(step => step.token.id)).toEqual(native.greedy.slice(3));
  expect(page.url()).not.toContain(encodeURIComponent(text));

  await page.getByRole("combobox", { name: "Saved step" }).selectOption("2");
  await expect(panel.getByText("Tokens actually generated", { exact: true })).toHaveCount(0);
  await expect(panel.getByRole("heading", { name: "Scores and chances" })).toHaveCount(0);
  await expect(input).toHaveValue(text);
  const beforeDeletion = await observe();
  expect(beforeDeletion.primary.source.step).toBe(2);
  expect(beforeDeletion.input).toMatchObject({ kind: "ids", ids: single.input.ids });
  await generate("Generate tokens");
  await expect(panel.getByText("Tokens actually generated", { exact: true })).toBeVisible();
  unlinkSync(resolve(assertDisposableDataDir(process.env.MODELLAB_E2E_DATA), "runs", run.id, "snapshots", "step_2.pt"));
  checkingDeletedSave = true;
  const pending = page.waitForResponse(response => response.url().endsWith("/api/model-prompt/generate"));
  await panel.getByRole("button", { name: "Continue from these tokens", exact: true }).press("Enter");
  const refusal = await pending;
  expect(refusal.status()).toBe(409);
  expect((await refusal.json()).error.code).toBe("checkpoint_changed");
  await expect(panel.getByRole("button", { name: "Reopen step 2" })).toBeVisible();
  await expect(panel.getByRole("heading", { name: "Scores and chances" })).toHaveCount(0);
  await expect(panel.getByText("Tokens actually generated", { exact: true })).toHaveCount(0);
  await expect(panel.getByRole("button", { name: "Continue from these tokens", exact: true })).toHaveCount(0);
  expect(expectedStaleConsole.length).toBeLessThanOrEqual(1);
  await consent.press("Space");
  await expect(input).toHaveCount(0);
  expect(calls).toEqual([
    "/api/model-prompt/observe", "/api/model-prompt/observe", "/api/model-prompt/observe",
    "/api/model-prompt/observe", "/api/model-prompt/generate", "/api/model-prompt/generate",
    "/api/model-prompt/observe", "/api/model-prompt/generate", "/api/model-prompt/generate",
  ]);
  expect(problems).toEqual([]);
  writeFileSync(info.outputPath("prompt-numerical-receipt.json"), JSON.stringify({
    run_id: run.id, native, prediction, attention, activations, generated, continued, stale_status: refusal.status(),
  }, null, 2));
});
