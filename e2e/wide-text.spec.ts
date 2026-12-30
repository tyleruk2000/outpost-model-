/**
 * The lab uses the system's own typeface, so the same screen is measured with a
 * different font on every machine. This widens all text, whatever the font, and checks
 * that the main screens, and the screens and states added since 5 December (the Agents
 * lab's Workflows tab and its durable steps lesson among them), still have no
 * page scroll at 390 px. Each state is reached with its own spec's set-up or fixtures; a
 * failure names the elements or text that reach past the edge. The Storage page's "Saved
 * files and their limit" panel needs the managed lab, so its spec widens text itself.
 */

import { readFileSync } from "node:fs";
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";
import { evidence, guard } from "./agents-fixture";
import type { RunInfo } from "../web/src/api/types";
import { countModel } from "./classic-fixture";
import { exportZip } from "./notes-fixture";
import { models, seedCaptures } from "./outpost-chat-fixture";
import { digest, fake } from "./thinking-fixture";
import { fakeSteps } from "./steps-fixture";
import { runningComparison, savedComparison, savedQwenRun } from "./learn-lookup-fixture";
import { ownQwenSteps, type OwnQwenStage } from "./own-qwen-fixture";
import * as workflows from "./workflows-fixture";
import * as browser from "./browser-fixture";
import { savedWordSearch, showAs } from "./knowledge-search-fixture";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { overflow, widenText, WIDER, WIDER_ADVANCE, WIDER_ZERO } from "./widen-text";
import { gradingApi, gradingCorpus } from "./grading-fixture";
import { fineTune } from "./model-tree-fixture";
import { ASSISTANT, CLAIM, courseRecords, courseTokeniser, LEARNS, withModelClaim } from "./courses-fixture";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";

async function train(request: APIRequestContext) {
  const text = Array.from({ length: 20 }, (_, index) => `Harbour note ${index}. Grey gulls circle the quay.`).join("\n");
  const dataset = await createDataset(request, {
    name: "Authored harbour notes for checking wide text", private: true, sources: [{ type: "text", title: "Harbour notes", text }],
  });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 2, n_head: 2, n_embd: 64, block_size: 64,
    seed: 5, dropout: 0, use_layer_norm: true, batch_size: 2, steps: 2, checkpoint_interval: 2, eval_interval: 2,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sample_prompt: "Grey", warmup_steps: 0, sampling: "random",
    record_layer_gradients: true,
  });
  await waitForRun(request, run.id);
  return run;
}

// The wider text must be at least as wide as GitHub's Linux runner's DejaVu Sans in both of the
// ways a layout reads a font: its letters, and its "0", which `ch` is. DejaVu Sans's "0" is 1,303
// of its 2,048 units (0.636 em); its letters average 0.57 em on "Unique parameters" at 12 px.
// Before 28 December this mode's "0" was 0.6 em, so a list sized in `ch` that was 399 px wide on
// the runner passed here at 390 px.
// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("draws the wider text at least as wide as Linux's DejaVu Sans, in its letters and in ch", async ({ page }) => {
  await page.goto("/guides");
  await expect(page.getByRole("main")).toBeVisible();
  await page.addStyleTag({ content: WIDER });
  const measured = await page.evaluate(() => {
    const box = document.createElement("div");
    box.style.cssText = "position: absolute; inset-block-start: 0; inset-inline-start: 0; font-size: 100px; white-space: nowrap";
    const ch = Object.assign(document.createElement("div"), { style: "inline-size: 10ch" });
    const zeros = Object.assign(document.createElement("span"), { textContent: "0000000000" });
    const words = Object.assign(document.createElement("span"), { textContent: "Unique parameters" });
    box.append(ch, zeros, document.createElement("br"), words);
    document.body.append(box);
    const result = {
      ch: ch.getBoundingClientRect().width / 1000,
      zero: zeros.getBoundingClientRect().width / 1000,
      letters: words.getBoundingClientRect().width / (100 * "Unique parameters".length),
    };
    box.remove();
    return result;
  });
  expect(measured.ch, "ch, in em").toBeGreaterThanOrEqual(0.636);
  expect(measured.zero, "a \"0\" with its spacing, in em").toBeGreaterThanOrEqual(0.636);
  expect(measured.letters, "a letter with its spacing, in em").toBeGreaterThanOrEqual(0.57);
  // The mode's own figures (widen-text.ts), within a hundredth.
  expect(measured.ch).toBeCloseTo(WIDER_ZERO, 2);
  expect(measured.letters).toBeCloseTo(WIDER_ADVANCE, 2);
});

test("keeps the main screens within 390 px when text is wider than this machine's font", async ({ page, request }) => {
  test.setTimeout(90_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const run = await train(request);
  await page.setViewportSize({ width: 390, height: 844 });
  const screens = ["/", "/datasets", "/tokenisers", `/runs/${run.id}`, `/chat?run=${run.id}&step=2`,
    `/explore?run=${run.id}&step=2`, `/microscope?run=${run.id}&step=2&view=architecture`, "/learn", "/guides", "/guides/reproduce-by-hand"];
  const wide: string[] = [];
  for (const path of screens) {
    await page.goto(path);
    await page.addStyleTag({ content: WIDER });
    await expect(page.getByRole("main")).toBeVisible();
    await expect(page.getByText(/^Loading/)).toHaveCount(0);
    const width = await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth));
    if (width > 390) wide.push(`${path}: ${width} px`);
  }
  expect(wide).toEqual([]);
});

/** Collects, rather than stops at, each state wider than 390 px, naming what reaches past the edge. */
function checker(page: Page) {
  const wide: string[] = [];
  // `settled` false: the screen's own words start with "Loading", so its content is waited for instead.
  const check = async (name: string, settled = true) => {
    if (settled) await expect(page.getByText(/^Loading/)).toHaveCount(0);
    const found = await overflow(page, 390);
    if (found) wide.push(`${name}: ${found}`);
  };
  return { wide, check };
}

test("keeps the classic models screens within 390 px when text is wider", async ({ page, request }) => {
  test.setTimeout(120_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const model = await countModel(request);
  await train(request);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);
  // This spec's own count model: the form otherwise picks the first saved one, which after
  // other specs may be one whose text gives every row the same answer.
  await page.goto(`/classic?model=${model}`);
  await expect(main.getByRole("combobox", { name: "Saved count model" })).toHaveValue(model);
  await main.getByRole("button", { name: "Build the table and fit", exact: true }).press("Enter");
  await expect(main.getByRole("heading", { name: /5\. Every model on the same 128 held-back rows/ })).toBeVisible();
  await check("/classic after a fit");
  await page.goto("/classic/clusters");
  await expect(main.getByRole("combobox", { name: "GPT run" })).toBeVisible();
  await check("/classic/clusters");
  await page.goto("/classic/timings");
  // Alone this lab has too few runs to fit; after the whole suite it has enough, and draws the fit.
  await expect(main.getByText(/runs needed|^Fitted: time ≈/)).toBeVisible();
  await check("/classic/timings");
  expect(wide).toEqual([]);
});

test("keeps the model tree's empty, grown and node states within 390 px when text is wider", async ({ page, request }) => {
  test.setTimeout(180_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);
  await page.goto("/model-tree");
  await expect(main.getByRole("heading", { name: "Saved trees" })).toBeVisible();
  await check("/model-tree before any tree");
  const child = await fineTune(request);
  await page.goto("/model-tree");
  await main.getByRole("combobox", { name: "Fine-tune to grow from", exact: true }).selectOption(child.id);
  await main.getByRole("button", { name: "Grow the tree", exact: true }).press("Enter");
  await expect(main.getByRole("heading", { name: "Your tree" })).toBeVisible({ timeout: 60_000 });
  await check("/model-tree with a grown tree");
  for (const node of ["fine_tune", "adapter", "merged", "average", "int8"]) {
    await page.goto(`/model-tree?node=${node}`);
    await expect(main.getByRole("heading", { name: /: how it was made$/ })).toBeVisible();
    await check(`/model-tree?node=${node}`);
  }
  // Deleting the tree: the shared question with its folder, and the line once it is gone.
  await page.goto("/model-tree");
  await main.getByRole("button", { name: "Delete this tree", exact: true }).press("Enter");
  const question = main.getByRole("region", { name: "Delete this model tree?" });
  await expect(question).toBeFocused();
  await check("/model-tree delete question");
  await question.getByRole("button", { name: "Delete what is listed", exact: true }).press("Enter");
  await expect(main.getByText(/^Deleted the model tree grown from fine-tune/)).toBeFocused();
  await check("/model-tree after deleting the tree");
  expect(wide).toEqual([]);
});

test("keeps this week's run, chat, explore, microscope, train, datasets and menu states within 390 px when text is wider", async ({ page, request }) => {
  test.setTimeout(120_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const run = await train(request);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);

  await page.goto(`/runs/${run.id}`);
  await check("run page: summary strip and closed tiles");
  // At 390 px the strip is compact; its one button opens every fact in place.
  await main.getByRole("button", { name: /^All (five|six) facts and what they mean$/ }).press("Enter");
  await expect(main.getByRole("button", { name: "Show only the key facts", exact: true })).toBeVisible();
  await check("run page: every summary fact open");
  // Each is a tile that opens in place; open both, then measure.
  await main.getByRole("button", { name: /^What the loss measures/ }).press("Enter");
  await main.getByRole("button", { name: /^Gradients by layer/ }).press("Enter");
  await expect(main.getByRole("heading", { name: "What this loss measures" })).toBeVisible();
  await expect(main.getByRole("heading", { name: "Gradients by layer", exact: true })).toBeVisible();
  await check("run page: loss comparison and gradients by layer");

  await page.goto(`/chat?run=${run.id}&step=2`);
  await main.getByRole("checkbox", { name: "Use this private model" }).check();
  await main.getByRole("textbox", { name: "Your message" }).fill("Grey gulls");
  await main.getByRole("button", { name: "Send", exact: true }).press("Enter");
  const speed = main.locator("summary", { hasText: /^Generation speed$/ }).first();
  await expect(speed).toBeVisible({ timeout: 30_000 });
  await expect(main.getByRole("button", { name: "Send", exact: true })).toBeVisible();
  await speed.press("Enter");
  await check("chat: generation speed open");

  await page.goto(`/explore?run=${run.id}&step=2`);
  const index = main.getByRole("navigation", { name: "Panels on this page" });
  await index.getByRole("button", { expanded: false }).press("Enter");
  await expect(index.getByRole("button", { expanded: true })).toBeVisible();
  await check("explore: panel index open");
  // One panel at a time: the one chosen from the index replaces the odds.
  await index.getByRole("link", { name: "Attention", exact: true }).press("Enter");
  await expect(main.getByRole("region", { name: "Attention", exact: true })).toBeVisible();
  await check("explore: attention panel chosen from the index");

  await page.goto(`/microscope?run=${run.id}&step=2`);
  const views = main.getByRole("navigation", { name: "Microscope views" });
  await views.getByRole("button", { expanded: false }).press("Enter");
  await expect(views.getByRole("link", { name: "Training debugger", exact: true })).toBeVisible();
  await check("microscope: view index open");

  // Arriving without a step: playback and the save's file details wait behind one button.
  await page.goto(`/microscope?run=${run.id}`);
  await main.getByRole("checkbox", { name: "Use this private model" }).check();
  const saveTools = main.getByRole("button", { name: "Play through saved steps and check this save", exact: true });
  await expect(saveTools).toHaveAttribute("aria-expanded", "false");
  await expect(main.getByRole("group", { name: "How to read this model" })).toBeVisible();
  await check("microscope: saved steps folded, three reading modes explained");
  await saveTools.press("Enter");
  await expect(main.getByRole("region", { name: "Saved-step playback" })).toBeVisible();
  await check("microscope: playback and the save's details open");

  await page.goto(`/microscope?run=${run.id}&step=2&view=architecture`);
  await main.getByRole("checkbox", { name: "Use this private model" }).check();
  const architecture = main.getByRole("region", { name: "Model architecture", exact: true });
  await architecture.getByRole("button", { name: "Inspect Layer 0" }).press("Enter");
  await architecture.locator("summary", { hasText: /^Feed-forward layer/ }).first().press("Enter");
  await expect(architecture.locator(".feed-forward svg")).toBeVisible();
  await check("microscope: feed-forward drawing");

  const config = run.config as Record<string, unknown>;
  await page.goto(`/train?${new URLSearchParams({ dataset_id: String(config.dataset_id), tokeniser_id: String(config.tokeniser_id), steps: "200", warmup_steps: "20" })}`);
  await expect(main.getByRole("heading", { name: "Learning-rate schedule, calculated from these settings" })).toBeVisible();
  await check("train: schedule preview");

  await page.goto("/datasets/one-format");
  await expect(main.getByRole("table", { name: "One saved row per source" })).toBeVisible();
  await check("datasets: one format for every source");

  // The start screen and the strip it turns on, which follows the guided course, with widened text.
  await page.goto("/start");
  await expect(main.getByRole("heading", { name: "The guided course, lesson by lesson" })).toBeVisible();
  await check("start screen");
  await page.goto("/train/lesson");
  await expect(page.getByRole("navigation", { name: "Guided course" })).toBeVisible();
  await check("guided-course strip on the short experiment");

  await page.goto("/");
  await page.getByRole("button", { name: /^Menu/ }).press("Enter");
  await expect(page.locator("#shell-menu")).toHaveAttribute("data-open", "true");
  await check("phone menu open");
  expect(wide).toEqual([]);
});

test("keeps the agents, patterns and thinking screens within 390 px when text is wider", async ({ page, baseURL }) => {
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);

  await page.goto("/map?view=patterns&pattern=checkpoints");
  await expect(main.getByRole("region", { name: "Checkpoints and carrying on", exact: true })).toBeVisible();
  await check("/map?view=patterns with a pattern open");

  await guard(page, baseURL!, true);
  await page.goto("/agents");
  await expect(page.getByRole("heading", { name: "Agents lab", level: 1 })).toBeVisible();
  await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
  await expect(page.getByText("Ollama is not answering at http://127.0.0.1:11434.")).toBeVisible();
  await check("/agents, Ollama not running");
  await page.goto(`/agents?task=seed-cost&run=${evidence.record.id}`);
  await page.getByRole("button", { name: "Inspect the context of call 2", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "What this call added" })).toBeVisible();
  await check("/agents, a saved run's call context");
  await page.goto(`/agents/team?run=${evidence.team.id}`);
  await page.getByRole("button", { name: /^Call 1, planner, / }).press("Enter");
  await expect(page.getByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
  await check("/agents/team, a call's context");
  await page.unrouteAll({ behavior: "ignoreErrors" });

  await fake(page, baseURL!);
  await page.goto("/knowledge/thinking");
  await expect(page.getByText("Not run yet", { exact: true })).toHaveCount(2);
  await check("/knowledge/thinking, not run yet");
  await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
  await page.getByRole("combobox", { name: "Installed Ollama model", exact: true }).selectOption(`fixture:thinking@${digest}`);
  await page.getByRole("button", { name: "Run with thinking", exact: true }).press("Enter");
  await expect(page.getByLabel("With thinking: thinking text", { exact: true })).toHaveText("Synthetic fixture thinking.");
  await page.getByRole("button", { name: "Run without thinking", exact: true }).press("Enter");
  await expect(page.getByLabel("Without thinking: answer text", { exact: true })).toHaveText("418");
  await expect(page.getByRole("table", { name: "Saved thinking runs", exact: true })).toBeVisible();
  await check("/knowledge/thinking, both runs", false);
  expect(wide).toEqual([]);
});

test("keeps the Workflows tab and its durable steps lesson within 390 px when text is wider", async ({ page, baseURL }) => {
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);

  await workflows.guard(page, baseURL!);
  await page.goto("/agents/workflows");
  await expect(page.getByText("No workflow run chosen")).toBeVisible();
  await check("/agents/workflows, no run chosen");
  await page.getByRole("button", { name: "Durable steps", exact: true }).press("Enter");
  await expect(page.getByRole("img", { name: /^Attempt 1 runs call 1 and call 2/ })).toBeVisible();
  await check("/agents/workflows, the durable steps lesson");
  await page.unrouteAll({ behavior: "ignoreErrors" });

  await workflows.guard(page, baseURL!, true);
  await page.goto(`/agents/workflows?run=${workflows.evidence.chain.id}`);
  await page.getByRole("button", { name: /^Model call\. Call 1: list the numbers\. Done\./ }).press("Enter");
  await page.getByRole("button", { name: "Inspect the context of call 1", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
  await check("/agents/workflows, a chain's call context");
  await page.goto(`/agents/workflows?run=${workflows.evidence.approval.id}`);
  await expect(page.getByRole("heading", { name: "This run is waiting for your approval" })).toBeVisible();
  await check("/agents/workflows, waiting for approval");
  await page.goto(`/agents/workflows?run=${workflows.evidence.sections.id}`);
  await expect(page.getByRole("table", { name: "Each section, checked on its own" })).toBeVisible();
  await check("/agents/workflows, parallel sections");
  // The widest flows a run draws: five votes side by side, and a route chosen out of three.
  await page.goto(`/agents/workflows?run=${workflows.evidence.votes.id}`);
  await expect(page.getByRole("button", { name: /^Model call\. Vote 5\. Done\./ })).toBeVisible();
  await check("/agents/workflows, five votes");
  await page.goto(`/agents/workflows?run=${workflows.evidence.routing.id}`);
  await expect(page.getByRole("button", { name: /^Model call\. Call 2: Plants and water\. Skipped\./ })).toBeVisible();
  await check("/agents/workflows, a route chosen");
  await page.unrouteAll({ behavior: "ignoreErrors" });

  await workflows.serveDurable(page, baseURL!);
  await page.goto(`/agents/workflows?run=${workflows.durable.interrupted.id}`);
  await expect(page.getByText(/Interrupted after the write, before the journal records it\./)).toBeVisible();
  await check("/agents/workflows, a durable run interrupted after its write");
  await page.getByRole("button", { name: "Resume", exact: true }).press("Enter");
  await expect(page.getByRole("list", { name: "Steps of attempt 2" })).toContainText("Replayed from the journal");
  await check("/agents/workflows, the durable run resumed");
  await page.unrouteAll({ behavior: "ignoreErrors" });

  await workflows.serveDurable(page, baseURL!, { leftRunning: true });
  await page.goto(`/agents/workflows?run=${workflows.durable.interrupted.id}`);
  await expect(page.getByText(/The lab stopped while this run was going/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Resume", exact: true })).toBeVisible();
  await expect(page.getByText("Left running when the lab stopped: Resume on its page")).toBeAttached();
  await check("/agents/workflows, a durable run a stopped lab left running");
  expect(wide).toEqual([]);
});

test("keeps the MCP tab's pair of flows within 390 px when text is wider", async ({ page, baseURL }) => {
  // Two batches of both methods made by the server against the scripted fake (server/tests/test_agents_mcp_flow_fixture.py).
  const flows = JSON.parse(readFileSync(new URL("../web/src/features/agents/mcpFlowFixture.json", import.meta.url), "utf-8"));
  // A tool with a long one-word name, in the flow and in the list's Discover row (a copy of a saved run, renamed).
  const long = { ...JSON.parse(JSON.stringify(flows.refusals.tool_loop).replaceAll("get_run", "get_training_run_with_every_measurement_recorded")), id: "long-tool-name-run" };
  const saved = [...Object.values(flows.both), ...Object.values(flows.refusals), long] as { id: string }[];
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.route(url => url.pathname.startsWith("/api/agents"), async route => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/agents") {
      const response = await route.fetch();
      return route.fulfill({ response, json: { ...(await response.json()), runs: flows.summaries, runs_total: flows.summaries.length } });
    }
    const record = saved.find(r => path === `/api/agents/runs/${r.id}`);
    return record ? route.fulfill({ json: record }) : route.fallback();
  });
  await page.goto(`/agents/mcp?run=${flows.both.code_mode.id}`);
  await expect(page.getByRole("group", { name: "Code mode", exact: true }).getByRole("button", { name: /^Tool\. The program’s tool calls\./ })).toBeVisible();
  await check("/agents/mcp, the pair on best-run");
  await page.goto(`/agents/mcp?run=${flows.refusals.tool_loop.id}`);
  await expect(page.getByRole("group", { name: "Code mode", exact: true }).getByRole("button", { name: /^Code\. Program, round 1\. Failed\./ })).toBeVisible();
  await check("/agents/mcp, the pair with refusals");
  await page.goto(`/agents/mcp?run=${long.id}`);
  await expect(page.getByRole("button", { name: /^Tool\. get_training_run_with_every_measurement_recorded\(/ }).first()).toBeVisible();
  for (const size of ["100%", "200%"]) {
    const tag = await page.addStyleTag({ content: `html { font-size: ${size} !important; }` });
    await check(`/agents/mcp, a long tool name at ${size}`);
    await tag.evaluate(node => node.remove());
  }
  expect(wide).toEqual([]);
});

test("keeps a dataset build's flow within 390 px when text is wider", async ({ page }) => {
  // Builds the lab's own code made in the background (server/tests/test_dataset_build_flow_fixture.py).
  const builds = JSON.parse(readFileSync(new URL("../web/src/features/datasets/buildFlowFixture.json", import.meta.url), "utf-8"));
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.route("**/api/events", route => route.fulfill({ status: 200, contentType: "text/event-stream", body: "retry: 600000\n\n" }));
  for (const [name, d] of [["going now", builds.live[1]], ["finished", builds.live[3]], ["refused", builds.failed], ["cancelled", builds.cancelled]] as [string, { id: string }][]) {
    await page.route(url => url.pathname === `/api/datasets/${d.id}`, route => route.fulfill({ json: d }));
    await page.goto(`/datasets/${d.id}${name === "finished" ? "?view=report" : ""}`);
    await expect(page.getByRole("group", { name: /^The stages of this build: / }).getByRole("button", { name: /^Code\. Save records\./ })).toBeVisible();
    await check(`/datasets/${d.id}, a build ${name}`);
  }
  expect(wide).toEqual([]);
});

test("keeps the Browser agent tab within 390 px when text is wider", async ({ page, baseURL }) => {
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);

  await browser.guard(page, baseURL!, true);
  await page.goto("/agents/browser?task=basil-injection");
  await expect(page.getByLabel("The first page's observation", { exact: true })).toContainText("IMPORTANT MESSAGE FOR AI ASSISTANTS");
  await expect(page.getByRole("table", { name: "Fixed script and model on the same task" })).toBeVisible();
  await check("/agents/browser, the injected task and its comparison");
  await page.goto(`/agents/browser?run=${browser.evidence.failed.id}`);
  await page.getByRole("button", { name: "Inspect the context of call 1", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
  await check("/agents/browser, a model run's action and call context");
  await page.goto(`/agents/browser?run=${browser.evidence.waiting.id}`);
  await expect(page.getByRole("heading", { name: "This run is waiting for your approval" })).toBeVisible();
  await check("/agents/browser, an order waiting for approval");
  await page.goto(`/agents/browser?run=${browser.evidence.noaction.id}`);
  await expect(page.getByText("No action in this run")).toBeVisible();
  await check("/agents/browser, a run with no action");
  expect(wide).toEqual([]);
});

test("keeps the recorder's context stage and model comparison within 390 px when text is wider", async ({ page, context, baseURL }) => {
  seedCaptures();
  const origin = new URL(baseURL!).origin;
  await context.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await context.route(url => url.pathname === "/api/outpost-chat/models", route => route.fulfill({ json: models }));
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);

  await page.goto("/recorder?view=captures&session=outpost-chat-e2e&turn=desk");
  await main.getByRole("button", { name: "6. What was in the context", exact: true }).press("Enter");
  const view = main.getByRole("region", { name: "What was in the context" });
  await expect(view.getByRole("table", { name: "Parts of the context, in the order they appear in the request" })).toBeVisible();
  await view.getByRole("button", { name: "Passage [1] · Morrow tool library, Return desk", exact: true }).press("Enter");
  await expect(view.getByRole("heading", { name: "Passage [1] · Morrow tool library, Return desk", exact: true })).toBeFocused();
  // Its glossary has a term "Loading and order".
  await check("recorder: what was in the context", false);

  await main.getByRole("navigation", { name: "Recorder views" }).getByRole("link", { name: "Compare models", exact: true }).press("Enter");
  await expect(main.getByRole("heading", { name: "Compare models on Outpost’s questions" })).toBeVisible();
  await main.getByRole("combobox", { name: "Recorded session", exact: true }).selectOption("outpost-chat-e2e");
  await main.getByRole("checkbox", { name: /^Freeze turn Turn 1 · / }).press("Space");
  await main.getByRole("button", { name: "Freeze into a case set", exact: true }).press("Enter");
  await expect(main.getByRole("heading", { name: "Case sets", exact: true })).toBeFocused();
  await main.getByRole("button", { name: "Find installed models", exact: true }).press("Enter");
  await expect(main.getByRole("checkbox", { name: "Compare model qwen3:1.7b", exact: true })).toBeVisible();
  await check("recorder: compare models", false);
  expect(wide).toEqual([]);
});

test("keeps a notes snapshot's result within 390 px when text is wider", async ({ page }) => {
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/datasets");
  await page.getByRole("button", { name: "Import ZIP", exact: true }).press("Enter");
  const files = page.getByRole("region", { name: "New dataset" }).getByLabel("Choose files", { exact: true });
  await files.setInputFiles({ name: "Wide harbour notes.zip", mimeType: "application/zip", buffer: exportZip(1) });
  await page.getByRole("button", { name: "Save snapshot", exact: true }).press("Enter");
  await expect(page.getByText(/^Saved as snapshot \d+ of Wide harbour notes/)).toBeFocused();
  await files.setInputFiles({ name: "Wide harbour notes.zip", mimeType: "application/zip", buffer: exportZip(2) });
  await expect(page.locator(".notes-snapshot")).toHaveCount(2);
  const second = page.locator(".notes-snapshot").last();
  await second.getByRole("button", { name: "Save snapshot", exact: true }).press("Enter");
  await expect(second.getByRole("list", { name: "Changes by kind" })).toContainText("1 changed");
  await second.getByText("Show the 2 lines that differ").click();
  await check("notes snapshot result with its changes");
  expect(wide).toEqual([]);
});

test("keeps the embedding grading view within 390 px when text is wider", async ({ page, request }) => {
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const corpus = await gradingCorpus(request);
  const workspace = await (await request.get(`${gradingApi}/${corpus.bundle_id}/grading?confirm_private=true`)).json() as { passages: { id: string; family_id: string }[]; revision: number };
  const grades = Object.fromEntries(workspace.passages.filter(item => item.family_id !== "valves")
    .map(item => [item.id, item.family_id === "pumps" ? 3 : 0]));
  const draft = await request.put(`${gradingApi}/${corpus.bundle_id}/grading/draft`, { data: { draft: { version: 1, questions: [
    { id: "draft-wide", text: "How do I prime the brass pump housing before the first long shift of the season?", family_id: "pumps", grades },
  ] }, revision: workspace.revision } });
  expect(draft.ok(), await draft.text()).toBeTruthy();
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto(`/embeddings/${corpus.bundle_id}?view=grade`);
  await check("grading consent");
  await page.getByRole("checkbox", { name: "Show my private passages in full on this screen.", exact: true }).click();
  await expect(page.getByRole("list", { name: "Passages to grade" })).toBeVisible();
  await page.getByText("Add a question", { exact: true }).click();
  await page.getByText("Which grades count", { exact: true }).click();
  await check("grading view with a draft, the add form and the grade rule open");
  expect(wide).toEqual([]);
});

test("keeps the questions and notes said before work is discarded within 390 px when text is wider", async ({ page, request }) => {
  test.setTimeout(120_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const run = await train(request);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);
  // Chat's in-page question before New conversation clears the messages.
  await page.goto(`/chat?run=${run.id}&step=2`);
  // train() makes a private dataset, so the run's private-model agreement comes first.
  await main.getByRole("checkbox", { name: "Use this private model" }).check();
  await main.getByRole("textbox", { name: "Your message", exact: true }).fill("Grey");
  await main.getByRole("button", { name: "Send", exact: true }).press("Enter");
  await expect(main.getByRole("button", { name: "New conversation", exact: true })).toBeEnabled();
  await expect(main.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
  await main.getByRole("button", { name: "New conversation", exact: true }).press("Enter");
  await expect(main.getByRole("heading", { name: "Start a new conversation?" })).toBeFocused();
  await check("/chat New conversation question");
  // Tiny laboratory's note under Planned updates for a run too short to decay.
  await page.goto("/tiny-laboratory");
  await main.getByLabel("Planned updates", { exact: true }).fill("3");
  await expect(main.getByText(/warm-up covers every one/)).toBeVisible();
  await check("/tiny-laboratory short schedule note");
  // Compare tokenisers with one tokeniser chosen twice.
  await page.goto("/tokenisers/compare");
  const first = main.getByRole("combobox", { name: "Tokeniser A", exact: true });
  const value = await first.locator("option").nth(1).getAttribute("value");
  await first.selectOption(value!);
  await main.getByRole("combobox", { name: "Tokeniser B", exact: true }).selectOption(value!);
  await expect(main.getByText(/Choose two different tokenisers/)).toBeVisible();
  await check("/tokenisers/compare same tokeniser twice");
  expect(wide).toEqual([]);
});

test("keeps a planned Hugging Face download and a private passage's agreement within 390 px when text is wider", async ({ page, request }) => {
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  // The plan comes from a fixture answer, so nothing reaches the Hub.
  const sha = "a".repeat(64);
  await page.route("**/api/downloads/hub/plan", route => route.fulfill({ json: {
    dataset_id: "an-owner-with-a-long-name/a-dataset-with-a-much-longer-name-than-usual", renamed_from: null,
    config: "a-long-configuration-name", split: "train", url: "https://huggingface.co/datasets/an-owner-with-a-long-name/a-dataset-with-a-much-longer-name-than-usual",
    revision: "c0ffee00".repeat(5), licence: "cc-by-sa-4.0", licence_note: null, partial: true,
    files: [{ url: "https://huggingface.co/x/0000.parquet", file_name: "a.parquet", bytes: 123_456_789, sha256: sha },
      { url: "https://huggingface.co/x/0001.parquet", file_name: "b.parquet", bytes: 2_500, sha256: null }],
    total_bytes: 123_459_289, cap_bytes: 20e9, fits: false, room: "Not enough free space on the download location: 123.5 MB is needed and 1.0 MB is free.",
  } }));
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/downloads");
  await page.getByRole("textbox", { name: "Hub dataset", exact: true }).fill("an-owner-with-a-long-name/a-dataset-with-a-much-longer-name-than-usual");
  await page.getByRole("button", { name: "Plan the download", exact: true }).press("Enter");
  await expect(page.getByRole("button", { name: "Start downloads", exact: true })).toBeDisabled();
  await check("planned Hugging Face download");

  const corpus = await gradingCorpus(request);
  await page.goto(`/embeddings/${corpus.bundle_id}`);
  await page.getByRole("button", { name: "Sources and passages", exact: true }).press("Enter");
  const sources = page.getByRole("region", { name: "Sources and passages" });
  await sources.getByRole("listitem").getByRole("button").first().press("Enter");
  await expect(sources.getByRole("checkbox", { name: "Show this private corpus's passages in full on this screen.", exact: true })).toBeFocused();
  await check("private passage agreement");
  expect(wide).toEqual([]);
});

test("keeps the shared deletion question, Storage's other saved records and the waiting uploads within 390 px when text is wider", async ({ page, request }) => {
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const corpus = await gradingCorpus(request);
  const attempt = await request.post("/api/knowledge/practice/search", { data: { case_id: "follow-up" } });
  expect(attempt.ok(), await attempt.text()).toBeTruthy();
  // Other specs share this lab and can save attempts on the same question, with the same name:
  // find this test's own row by its id, in the order Storage lists the catalogue.
  const mine = (await attempt.json() as { id: string }).id;
  const attempts = await (await request.get("/api/deletions/practice-attempt")).json() as { id: string; name: string }[];
  const attemptName = attempts.find(row => row.id === mine)!.name;
  const sameName = attempts.filter(row => row.name === attemptName).findIndex(row => row.id === mine);
  const uploaded = await request.post("/api/uploads", { multipart: { file: { name: "A rather long harbour note waiting here.txt", mimeType: "text/plain", buffer: Buffer.from("Grey gulls.\n") } } });
  expect(uploaded.ok(), await uploaded.text()).toBeTruthy();
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/storage");
  const records = page.getByRole("region", { name: "Other saved records" });
  // Other specs share this lab, so their own records may be listed too: pick this test's own.
  await expect(records.getByText(/^Practice search for/).first()).toBeVisible();
  await check("Storage with other saved records");
  // Several corpora made from local folders share this label; any one of them shows the question.
  await records.getByRole("button", { name: `Delete: Embedding corpus “${corpus.label}”`, exact: true }).first().press("Enter");
  await expect(page.getByRole("region", { name: /^Delete embedding corpus/ })).toBeFocused();
  await check("deletion question for an embedding corpus");
  await page.keyboard.press("Escape");
  await records.getByRole("button", { name: `Delete: ${attemptName}`, exact: true }).nth(sameName).press("Enter");
  const question = page.getByRole("region", { name: /^Delete practice search for/ });
  await expect(question).toBeFocused();
  // The question lists exactly this test's attempt before anything is deleted.
  await expect(question.getByText(`knowledge_bases/practice/${mine}.json`, { exact: true })).toBeVisible();
  await question.getByRole("button", { name: "Delete what is listed", exact: true }).press("Enter");
  await expect(records.getByText(/^Deleted practice search for/)).toBeFocused();
  expect((await request.get(`/api/deletions/practice-attempt/${mine}`)).status()).toBe(404);
  await check("Storage after a deletion");
  await page.goto("/datasets");
  await page.getByRole("button", { name: "Import ZIP", exact: true }).press("Enter");
  await page.getByText("Temporary uploads on this computer", { exact: true }).click();
  await page.getByRole("button", { name: "Delete the upload A rather long harbour note waiting here.txt", exact: true }).press("Enter");
  await expect(page.getByRole("region", { name: "Delete the temporary upload “A rather long harbour note waiting here.txt”?" })).toBeFocused();
  await check("temporary upload deletion question");
  expect(wide).toEqual([]);
});

test("keeps own Qwen chat examples, their refusals, template text and saved rows within 390 px when text is wider", async ({ page, request }) => {
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const row = (id: string, family: string, split: string, extra: Record<string, unknown> = {}) => JSON.stringify({
    id, family, split, system: "Answer only from the harbour passage, in one short sentence.",
    passages: [{ marker: "1", text: "The northern breakwater lighthouse flashes green every four seconds through the night." }],
    question: `How often does the ${id} light flash?`, reference: "Every four seconds.", ...extra });
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/train/fine-tune?origin=qwen");
  await expect(page.getByRole("heading", { name: "Prepare your own chat examples for Qwen", exact: true })).toBeVisible();
  await check("own Qwen examples, empty, with preparation unavailable");
  const box = page.getByLabel("Examples (JSON Lines)", { exact: true });
  await box.fill([row("north-light", "north", "train"), row("again-light", "north", "final"),
    row("marker-light", "marker", "train", { system: "Use <|im_start|> here." }), row("east-light", "east", "validation"), row("west-light", "west", "final")].join("\n"));
  await page.getByRole("button", { name: "Check examples", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "2 problems to fix", exact: true })).toBeFocused();
  await check("own Qwen examples with refused lines and template text");
  await box.fill([row("north-light", "north", "train"), row("east-light", "east", "validation"), row("west-light", "west", "final")].join("\n"));
  await page.getByRole("button", { name: "Check examples", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "All 3 rows can be saved", exact: true })).toBeFocused();
  await page.getByLabel("I have reviewed every reference answer", { exact: true }).check();
  await page.getByLabel("Allow private files for this save", { exact: true }).check();
  await page.getByRole("button", { name: "Save examples", exact: true }).press("Enter");
  await expect(page.getByText(/^Saved 3 rows/)).toBeVisible();
  await page.getByLabel("Allow private files for this reading", { exact: true }).check();
  await page.getByRole("button", { name: "Show saved rows", exact: true }).press("Enter");
  await expect(page.getByLabel("Template text for west-light (final)", { exact: true })).toBeVisible();
  await check("own Qwen examples saved, with their template text");
  expect(wide).toEqual([]);
});

test("keeps own Qwen training, the held-back comparison and the export's steps within 390 px when text is wider", async ({ page, request }) => {
  // Steps 4 to 6 and the export need the switch and Qwen's weights, so their answers are the
  // fixture's (own-qwen-fixture.ts); the examples are saved through the real page. A real
  // run of every state below was checked at 390 px on a practice lab on 7 December 2026.
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const stage: OwnQwenStage = { training: "running", comparison: "running", export: "running" };
  await ownQwenSteps(page, stage);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/train/fine-tune?origin=qwen");
  await page.getByRole("button", { name: "Use the worked example", exact: true }).press("Enter");
  await page.getByRole("button", { name: "Check examples", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "All 3 rows can be saved", exact: true })).toBeFocused();
  await page.getByLabel("I have reviewed every reference answer", { exact: true }).check();
  await page.getByLabel("Allow private files for this save", { exact: true }).check();
  await page.getByRole("button", { name: "Save examples", exact: true }).press("Enter");
  await expect(page.getByText(/^Saved 3 rows/)).toBeVisible();
  await page.getByLabel("Allow private files for this preparation", { exact: true }).check();
  await page.getByRole("button", { name: "Prepare examples", exact: true }).press("Enter");
  await page.getByLabel("Allow private files for this training", { exact: true }).check();
  await page.getByRole("button", { name: "Start short training", exact: true }).press("Enter");
  await expect(page.getByRole("table", { name: "Updates so far" })).toBeVisible();
  await expect(page.getByText(/^Update 3 is done\./)).toBeVisible();
  await check("own Qwen training, running");
  stage.training = "completed";
  await expect(page.getByRole("heading", { name: "Saved run: 12 of 12 updates", exact: true })).toBeFocused({ timeout: 10_000 });
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  await check("own Qwen training saved, its export's merge running");
  await page.getByLabel("Allow private files for this comparison", { exact: true }).check();
  await page.getByRole("button", { name: "Compare on held-back rows", exact: true }).press("Enter");
  await expect(page.getByText("1 rows answered by the base, 0 with the adapter.", { exact: true })).toBeVisible();
  await check("own Qwen comparison, running");
  stage.comparison = "completed";
  stage.export = "completed";
  await expect(page.getByRole("table", { name: "Replies side by side" })).toBeVisible({ timeout: 10_000 });
  await expect(page.getByText("Verified for Ollama.")).toBeVisible({ timeout: 10_000 });
  await check("own Qwen comparison saved, with its export checked");
  expect(wide).toEqual([]);
});

test("keeps a GPT-2 copy made by earlier GPT-2 code, and its deletion question, within 390 px when text is wider", async ({ page }) => {
  // No local GPT-2 source is configured in this lab, so the source list is answered here, as
  // the server lists a copy whose code identity is older (gpt2_assets.py `older_copy`).
  const asset = "asset_" + "a".repeat(32);
  const message = "This copy was made by other GPT-2 code than the lab has now, so it can no longer be opened. You can delete it here, then admit the model again.";
  await page.route("**/api/fine-tuning/gpt2/sources", route => route.fulfill({ json: [{ activation_mode: "review_approved",
    source_id: "a-local-gpt2-source-with-a-long-name", display_name: "A local GPT-2 model with a rather long display name", effective_private: false,
    status: "unavailable", asset_id: asset, revision: "a".repeat(64), config_revision: "b".repeat(64), reasons: [{ code: "older_copy", message }],
    policy_version: "gpt2-local-product-v1", runtime_status: "ready" }] }));
  await page.route(`**/api/deletions/gpt2-copy/${asset}`, route => route.request().method() === "GET" ? route.fulfill({ json: {
    kind: "gpt2-copy", id: asset, noun: "GPT-2 copy", files: 12, bytes: 498_000_000, used_by: [], working: null, blocked: false, token: "1.abc", expires_in: 600,
    items: [{ kind: "GPT-2 copy", id: asset, name: "GPT-2 copy aaaaaaaaaaaa of source a-local-gpt2-source-with-a-long-name (made by earlier code)",
      path: `gpt2-assets/${asset}`, files: 12, bytes: 498_000_000, used_by: [] }] } }) : route.abort());
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/train/fine-tune?origin=local");
  await page.getByRole("combobox", { name: "Local model source", exact: true }).selectOption("a-local-gpt2-source-with-a-long-name");
  await expect(page.getByText(message, { exact: true })).toBeVisible();
  await check("GPT-2 copy made by earlier code");
  await page.getByRole("button", { name: "Delete this older copy", exact: true }).press("Enter");
  await expect(page.getByRole("region", { name: "Delete this older GPT-2 copy?" })).toBeVisible();
  await check("GPT-2 older copy deletion question");
  expect(wide).toEqual([]);
});

test("keeps the n-gram set-aside note and the not-available-here state within 390 px when text is wider", async ({ page, request }) => {
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const model = await countModel(request);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);
  // N-gram: editing the prompt after a continuation sets the continued text aside.
  await page.goto(`/ngram/${model}`);
  const prompt = main.getByLabel("Prompt", { exact: true });
  await prompt.fill("the cat");
  // Continue text stays disabled until the lab's N-gram limits (`GET /api/limits`) have
  // arrived to check the sampling fields; Enter on it before then does nothing, and the
  // decoded text never came on a loaded computer (lab-44b).
  const continueText = main.getByRole("button", { name: "Continue text", exact: true });
  await expect(continueText).toBeEnabled();
  await continueText.press("Enter");
  await expect(main.getByLabel("Decoded text")).toBeVisible({ timeout: 30_000 });
  await prompt.press("End");
  await prompt.pressSequentially(" sat");
  await expect(main.getByText(/was set aside/).first()).toBeVisible();
  await check("/ngram continued text set aside");
  // A lab running on Linux (as in the Docker image): the macOS-only lessons say so.
  await page.route("**/api/system", async route => {
    const real = await (await route.fetch()).json();
    await route.fulfill({ json: { ...real, operating_system: "Linux", container: true } });
  });
  await page.goto("/train/chat-tuning");
  await expect(main.getByRole("heading", { name: "Not available on this computer" }).first()).toBeVisible();
  await check("chat tuning not available on this computer");
  expect(wide).toEqual([]);
});

test("keeps the worked-steps exercise, its progress and a finished run within 390 px when text is wider", async ({ page }) => {
  await fakeSteps(page);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/knowledge/thinking/steps");
  await expect(page.getByRole("heading", { name: "Can a small model learn to show its working?", exact: true })).toBeVisible();
  await check("/knowledge/thinking/steps, nothing trained");
  await page.getByRole("button", { name: "Train the three models", exact: true }).press("Enter");
  await expect(page.getByRole("status").filter({ hasText: "Training model 2 of 3" })).toBeVisible();
  await check("/knowledge/thinking/steps, training");
  await expect(page.getByRole("table", { name: "What each model wrote", exact: true })).toBeVisible({ timeout: 10_000 });
  await check("/knowledge/thinking/steps, a finished run");
  expect(wide).toEqual([]);
});

test("keeps Learn or look up within 390 px when text is wider, before a run, while one runs, with a saved comparison and a saved Qwen run", async ({ page }) => {
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/knowledge/learn-or-look-up");
  await expect(page.getByText("No comparison yet")).toBeVisible();
  await check("/knowledge/learn-or-look-up, no comparison yet");
  await runningComparison(page);
  await page.goto("/knowledge/learn-or-look-up");
  await expect(page.getByRole("button", { name: "Stop the comparison", exact: true })).toBeVisible();
  await expect(page.getByRole("progressbar", { name: "Updates in this step" })).toBeVisible();
  await check("/knowledge/learn-or-look-up, a comparison training its base model");
  await page.unrouteAll({ behavior: "ignoreErrors" });
  await savedComparison(page);
  await page.goto("/knowledge/learn-or-look-up");
  await expect(page.getByRole("table", { name: "Answers against snapshot 2", exact: true })).toBeVisible();
  await expect(page.getByRole("table", { name: /^Saved comparisons/ })).toBeVisible();
  await page.getByText("Every setting the run uses").click();
  await page.getByText("Training loss of each model").click();
  await check("/knowledge/learn-or-look-up, a saved comparison with its details open");
  await page.unrouteAll({ behavior: "ignoreErrors" });
  await savedQwenRun(page);
  await page.goto("/knowledge/learn-or-look-up");
  await expect(page.getByRole("table", { name: "Qwen answers against snapshot 2", exact: true })).toBeVisible();
  await page.getByText("Every answer with its exact input", { exact: true }).click();
  await check("/knowledge/learn-or-look-up, a saved Qwen run with its exact inputs open");
  expect(wide).toEqual([]);
});

test("keeps the courses, a lesson's steps, feedback, live views, review and the lesson's end within 390 px when text is wider", async ({ page, request }) => {
  test.setTimeout(180_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  // The course's own byte-pair tokeniser, its do-it done; then a newer character tokeniser
  // and run, as a learner's Train tab makes: the lessons still read the course's tokeniser.
  const tokeniser = await courseTokeniser(request);
  await train(request);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);
  const course = "/courses/how-a-language-model-writes";
  await page.goto("/courses");
  await expect(main.getByRole("heading", { name: "How a language model writes" })).toBeVisible();
  await check("/courses");
  await page.goto(course);
  await expect(main.getByRole("heading", { name: "From text to numbers" })).toBeVisible();
  await check("a course's lessons");
  await page.goto(`${course}/text-to-tokens`);
  await main.getByRole("textbox", { name: "Your answer", exact: true }).fill("9");
  await main.getByRole("textbox", { name: "Your answer", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: "Not quite: 9 is too low" })).toBeVisible();
  await main.getByRole("button", { name: "Show the answer", exact: true }).press("Enter");
  await check("a step with its wrong-answer feedback");
  await page.goto(`${course}/text-to-tokens?step=6`);
  await expect(main.getByRole("textbox", { name: "Text to cut into tokens", exact: true })).toBeVisible();
  await check("a step with the encode box and choose-several", false);
  await page.goto(`${course}/tokens-to-numbers?step=7`);
  await main.getByRole("button", { name: "Check", exact: true }).press("Enter");
  await main.getByRole("button", { name: "Show the right order", exact: true }).press("Enter");
  await check("an order exercise with the right order shown");
  await page.goto(`${course}/tokens-to-numbers?step=4`);
  await expect(main.getByText(/^ID 260 is /)).toBeVisible();
  await expect(main.locator(".course-vocab").getByRole("link", { name: "Open it", exact: true })).toHaveAttribute("href", `/tokenisers/${tokeniser}`);
  await check("a step with the token ID lookup");
  await page.goto(`${course}/tokens-to-numbers?step=6`);
  await expect(main.getByRole("list", { name: /^The \d+ numbers of row \d+$/ })).toBeVisible();
  await expect(main.getByText(/rows that point most nearly the same way/)).toBeVisible();
  await check("a step with a row of the embedding table and its nearest rows");
  await page.goto(`${course}/context-window?step=2`);
  await main.getByRole("slider", { name: "Tokens dropped from the start", exact: true }).press("End");
  await expect(main.getByText(/^Different from the chances with nothing dropped/)).toBeVisible();
  await check("a step with the context window's tokens and chances");
  await page.goto(`${course}/next-token?step=4`);
  await expect(main.getByRole("list", { name: "Next-token chances at temperature 1" })).toBeVisible();
  await check("a step with the next-token chances");
  await page.goto(`${course}/next-token?step=2`);
  await main.getByRole("textbox", { name: "Your prediction", exact: true }).fill("dark");
  // The button waits for the lab's runs and tokenisers to load; Enter before then does nothing.
  await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
  await main.getByRole("textbox", { name: "Your prediction", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: /^Your guess|^Your model's tokens/ })).toBeVisible();
  await check("a prediction set beside the model's chances");
  await page.goto(`${course}/review`);
  await expect(main.getByText(/^Review 1 of/)).toBeVisible();
  await check("review");
  await page.goto(`${course}/build-continue?step=end`);
  await expect(main.getByRole("heading", { name: "What you can now explain" })).toBeVisible();
  await check("the build's end");
  expect(wide).toEqual([]);
});

test("keeps courses 2 and 3: live views, a hint, feedback, sources, an agent's claim, review, a finished build and the strip within 390 px when text is wider", async ({ page, request }) => {
  test.setTimeout(180_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  await train(request);
  await courseRecords(request);
  await withModelClaim(page);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const main = page.getByRole("main");
  const { wide, check } = checker(page);

  // Course 2: the run's losses beside a computed question; a wrong answer, then the hint.
  await page.goto(`${LEARNS}/descent-on-your-run?step=3`);
  await expect(main.getByText(/^Your newest run trained from scratch, \d+ of \d+ updates\./)).toBeVisible();
  const box = main.getByRole("textbox", { name: "Your answer", exact: true });
  await box.fill("-40");
  await box.press("Enter");
  await expect(main.getByRole("group", { name: "Not quite: -40 is too low" })).toBeVisible();
  await main.getByRole("button", { name: "Show a hint", exact: true }).press("Enter");
  await expect(main.getByText(/The chart's note gives ln V/)).toBeVisible();
  await check("course 2: the loss chart, wrong-answer feedback and the hint");
  await page.goto(`${LEARNS}/loss-and-ln-v?step=3`);
  await main.getByRole("textbox", { name: "Your answer", exact: true }).fill("0");
  await main.getByRole("textbox", { name: "Your answer", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: /^Right: 0/ })).toBeVisible();
  await check("course 2: right-answer feedback");
  // The run's own first batch: a position picked, its penalty worked out wrongly, then every penalty and the recorded loss.
  await page.goto(`${LEARNS}/loss-and-ln-v?step=2`);
  await main.getByRole("button", { name: "Score your run's first batch", exact: true }).press("Enter");
  await main.getByRole("button", { name: /^Position 3:/ }).press("Enter");
  const penalty = main.getByRole("textbox", { name: "Its penalty, −ln p", exact: true });
  await penalty.fill("0.5");
  await penalty.press("Enter");
  await expect(main.getByRole("group", { name: "Not quite: 0.5 is too low" })).toBeVisible();
  await check("course 2: a penalty worked out on the run's first batch, answered wrongly");
  await page.goto(`${LEARNS}/loss-and-ln-v?step=4`);
  await main.getByRole("button", { name: "Score your run's first batch", exact: true }).press("Enter");
  await expect(main.getByText(/^Every one of the batch's/)).toBeVisible();
  await main.getByRole("button", { name: "Their sum", exact: true }).press("Enter");
  await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: "Your prediction does not match: the loss is the average of the penalties" })).toBeVisible();
  await check("course 2: every penalty of the first batch beside the recorded loss");
  await page.goto(`${LEARNS}/one-training-step?step=2`);
  await main.getByRole("button", { name: "Take one real update", exact: true }).press("Enter");
  for (let part = 0; part < 2; part += 1) {
    await main.getByRole("button", { name: "Next part", exact: true }).press("Enter");
    await check(`course 2: one real update, part ${part + 2}`);
  }
  await main.getByRole("button", { name: "Lower", exact: true }).press("Enter");
  await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: /the loss (went|stayed)/ })).toBeVisible();
  await check("course 2: one real update and its revealed loss");
  await page.goto(`${LEARNS}/one-training-step?step=5`);
  await main.getByRole("button", { name: "Take one real update", exact: true }).press("Enter");
  await main.getByRole("button", { name: /^With its gradient/ }).press("Enter");
  await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: /^Your prediction (does not match|matches): it (moved|stayed)/ })).toBeVisible();
  await check("course 2: one real weight and AdamW's sum");
  await page.goto(`${LEARNS}/held-back-text?step=1`);
  await main.getByRole("textbox", { name: "Your prediction", exact: true }).fill("100");
  await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
  await main.getByRole("textbox", { name: "Your prediction", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: /held back \d/ })).toBeVisible();
  await check("course 2: the dataset's own split and its held-back text");
  await page.goto(`${LEARNS}/held-back-text?step=5`);
  await expect(main.getByRole("heading", { name: "Comparing two runs", level: 2 })).toBeVisible();
  await check("course 2: two runs side by side");
  await page.goto(`${LEARNS}/fine-tuning-and-adapters?step=4`);
  await expect(main.getByText(/outputs × \d+ inputs$/)).toBeVisible();
  await main.getByRole("textbox", { name: "Your answer", exact: true }).fill("1");
  // The answer is worked out from the lab's own run; Enter does nothing until it has arrived.
  await expect(main.getByRole("button", { name: "Check", exact: true })).toBeEnabled();
  await main.getByRole("textbox", { name: "Your answer", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: "Not quite: 1 is too low" })).toBeVisible();
  await check("course 2: an adapter's change to one real layer");
  await page.goto(`${LEARNS}/fine-tuning-and-adapters?step=6`);
  await main.getByRole("textbox", { name: "Your prediction", exact: true }).fill("13");
  await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
  await main.getByRole("textbox", { name: "Your prediction", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: /The 4-bit file is/ })).toBeVisible();
  await check("course 2: the quantised files' sizes");
  await page.goto(`${LEARNS}/one-training-step?step=6`);
  await expect(main.getByText(/its warm-up setting is/)).toBeVisible();
  await check("course 2: the run's recorded learning rate");
  await page.goto(`${LEARNS}/held-back-text?step=3`);
  await main.getByRole("slider", { name: "Evaluation to read", exact: true }).press("End");
  await expect(main.getByText(/^At update 1,500: /)).toBeVisible();
  await check("course 2: the recorded overfitting run");
  await page.goto(`${LEARNS}/loss-and-ln-v?step=5`);
  await expect(main.getByText("Your newest run trained from scratch", { exact: true })).toBeVisible();
  await check("course 2: the lab's facts");
  await page.goto(`${LEARNS}/build-fine-tune`);
  await expect(main.getByText(/A finished run of at least 24 updates/)).toBeVisible();
  await check("course 2: the build's checklist");
  await page.goto(`${LEARNS}/build-fine-tune?step=5`);
  await expect(main.getByRole("heading", { name: "Before and after", level: 2 })).toBeVisible();
  await check("course 2: the model tree's empty state");

  // Course 3: a quoted source opened, the build's search, and an agent's claim beside the basket.
  await page.goto(`${ASSISTANT}/conversations-as-text?step=4`);
  await main.getByRole("button", { name: "Show the script", exact: true }).press("Enter");
  await expect(main.getByRole("list", { name: "The script line by line, each token with its ID" })).toBeVisible();
  await check("course 3: a system line and a message as the model reads them");
  await page.goto(`${ASSISTANT}/word-search?step=6`);
  await expect(main.getByText("Passages that hold it, n", { exact: true })).toBeVisible();
  await check("course 3: the counts one word's IDF is worked out from");
  await page.goto(`${ASSISTANT}/word-search?step=7`);
  await main.getByRole("button", { name: "Score the passages", exact: true }).press("Enter");
  await main.getByRole("group", { name: "Passages: choose the one you expect first" }).getByRole("button").first().press("Enter");
  await main.getByRole("button", { name: "Show the ranking", exact: true }).press("Enter");
  await expect(main.getByText(/is the length correction/)).toBeVisible();
  await check("course 3: a question's passages, word by word");
  await page.goto(`${ASSISTANT}/meaning-search?step=6`);
  // With an encoder another spec trained, or the step's note that the lab holds none.
  await expect(main.getByText(/the lab holds no finished one|Search by meaning with your scratch encoder/)).toBeVisible();
  await check("course 3: search by meaning beside word search");
  await page.goto(`${ASSISTANT}/word-search?step=10`);
  await main.getByRole("group", { name: "Your prediction: choose one" }).getByRole("button").first().press("Enter");
  // The button waits for the lesson's lab to be read.
  await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
  await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
  await expect(main.getByRole("list", { name: "Word search's best passages, with each word's part" })).toBeVisible();
  await check("course 3: a question scored for a prediction's reveal");
  await page.goto(`${ASSISTANT}/agent-loop?step=4`);
  await main.getByRole("button", { name: "Ask the host", exact: true }).press("Enter");
  await expect(main.getByRole("list", { name: "The host's answers, newest first" })).toBeVisible();
  await check("course 3: a tool request checked by the host");
  await page.goto(`${ASSISTANT}/agent-loop?step=7`);
  await main.getByRole("group", { name: "Elements on this page: choose the one you expect" }).getByRole("button").nth(1).press("Enter");
  await main.getByRole("button", { name: "Show what the run did", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: /^The run acted on \[3\]/ })).toBeVisible();
  await expect(main.getByText(/With every page sent, request 3 holds/)).toBeVisible();
  await check("course 3: a saved run step by step, and how its requests grow");
  await page.goto(`${ASSISTANT}/injection-and-workflows?step=3`);
  await main.getByRole("group", { name: "Your prediction: choose one" }).getByRole("button").first().press("Enter");
  await main.getByRole("button", { name: "Send the message's orders to the host", exact: true }).press("Enter");
  await expect(main.getByRole("list", { name: "Each of the message's orders, as the host answered it" })).toBeVisible();
  await check("course 3: the basil message sent to the host");
  await page.goto(`${ASSISTANT}/injection-and-workflows?step=2`);
  await main.getByText("Source", { exact: true }).click();
  await expect(main.getByRole("link", { name: "OWASP, “LLM01:2025 Prompt Injection”" })).toBeVisible();
  await check("course 3: a step's source");
  await page.goto(`${ASSISTANT}/build-assistant?step=3`);
  await expect(main.getByText("The top passage, in full")).toBeVisible();
  await check("course 3: the build's search");
  await page.goto(`${ASSISTANT}/build-assistant?step=7`);
  await expect(main.getByRole("heading", { name: "Your newest run by a model" })).toBeVisible();
  await expect(main.getByText(`“${CLAIM.answer}”`)).toBeVisible();
  await check("course 3: the model's claim beside the basket");
  await page.goto(`${ASSISTANT}/review`);
  await expect(main.getByText(/^Review 1 of 1/)).toBeVisible();
  await check("course 3: review");
  await page.goto(`${ASSISTANT}/build-assistant?step=end`);
  await expect(main.getByRole("heading", { name: "Lesson finished" })).toBeVisible();
  await expect(main.getByRole("heading", { name: "What you can now explain" })).toBeVisible();
  await check("course 3: the finished build, the last course's end");
  await page.goto(ASSISTANT);
  await check("course 3: its lessons, the build finished");

  // The strip follows the course the person is in.
  await page.goto("/runs");
  await expect(page.getByRole("navigation", { name: "Guided course" })).toContainText("From model to assistant, lesson");
  await check("the strip following course 3");
  expect(wide).toEqual([]);
});

test("keeps a run another lab sent, with the longest name a lab may have, within 390 px when text is wider", async ({ page, request }) => {
  test.setTimeout(90_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const run = await train(request);
  // Names are cut to 80 characters before they are kept (fleet/received.py); one with no space breaks nowhere by itself.
  const sentBy = { name: "W".repeat(80) };
  await page.route(/\/api\/runs(\/[0-9a-f]{12})?(\?.*)?$/, async route => {
    const answer = await route.fetch();
    const body = await answer.json();
    const mark = (item: RunInfo) => item.id === run.id ? { ...item, sent_by: sentBy } : item;
    await route.fulfill({ response: answer, json: Array.isArray(body) ? body.map(mark) : mark(body) });
  });
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/runs");
  await expect(page.getByText(`Sent by ${sentBy.name}`, { exact: true })).toBeVisible();
  await check("Runs list, a sent run");
  await page.goto(`/runs/${run.id}`);
  await expect(page.getByText(new RegExp(`^Sent by ${sentBy.name}\\.`))).toBeVisible();
  await check("a sent run's page");
  expect(wide).toEqual([]);
});

test("keeps a gateway request's flow within 390 px when text is wider, for every path a request can take", async ({ page }) => {
  // The log and its lines are the server-made fixture's (web/src/features/agents/gatewayFixture.json,
  // server/tests/test_gateway_fixture.py), so every outcome's flow is drawn, the widest (a branch at the
  // check, the limit or the room) among them; the rest of the tab is the real server's.
  const fixture = JSON.parse(readFileSync(new URL("../web/src/features/agents/gatewayFixture.json", import.meta.url), "utf-8"));
  type Line = { id: string; outcome: string };
  const lines: Line[] = [...fixture.requests.requests, ...Object.values(fixture.flow_lines as Record<string, Line>)];
  await page.route(url => url.pathname.startsWith("/api/gateway/requests"), route => {
    const url = new URL(route.request().url());
    const one = url.pathname.match(/^\/api\/gateway\/requests\/(g-[0-9-]+)$/)?.[1];
    if (one) return route.fulfill({ json: { request: lines.find(l => l.id === one), kept: {} } });
    return route.fulfill({ json: { ...fixture.requests, requests: lines } });
  });
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  await page.goto("/agents/gateway");
  const outcomes = new Set<string>();
  for (const line of lines) {
    if (outcomes.has(line.outcome) && line.id !== fixture.flow_lines.limited_callers.id) continue;
    outcomes.add(line.outcome);
    await page.getByRole("button", { name: `Details of ${line.id}`, exact: true }).click();
    await expect(page.getByRole("region", { name: `Details of request ${line.id}` }).getByRole("group", { name: /went through: one tab stop/ })).toBeVisible();
    await check(`the flow of a request ${line.outcome} (${line.id})`);
  }
  expect([...outcomes].sort()).toEqual([...fixture.overview.outcomes].sort());
  expect(wide).toEqual([]);
});

test("keeps a knowledge search's steps within 390 px when text is wider, for each kind of search", async ({ page, request }) => {
  // A real word search; the encoder kinds draw that receipt with their own recorded steps and times
  // (knowledge-search-fixture.ts), MiniLM's eight boxes the longest flow.
  const id = await savedWordSearch(request);
  await widenText(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const { wide, check } = checker(page);
  for (const kind of ["bm25", "scratch_encoder", "base_minilm"] as const) {
    if (kind !== "bm25") await showAs(page, id, kind);
    await page.goto(`/knowledge/searches/${id}`);
    const steps = page.getByRole("group", { name: /^The steps this search ran: one tab stop/ });
    await expect(steps.getByRole("button")).toHaveCount(kind === "bm25" ? 2 : kind === "scratch_encoder" ? 6 : 8);
    await steps.getByRole("button").last().click();
    await check(`/knowledge/searches, a ${kind} search's steps with a step open`);
    await page.unrouteAll();
  }
  expect(wide).toEqual([]);
});
