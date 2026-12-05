import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { lstat, realpath, rm } from "node:fs/promises";
import { mkdtempSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext, type Locator, type Page, type TestInfo } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const layouts = [[1440, 1000, "light"], [1440, 1000, "dark"], [390, 844, "light"], [390, 844, "dark"]] as const;
const python = resolve("../server/.venv/bin/python");
const server = resolve("../server");

function health(page: Page, baseURL: string) {
  const problems: string[] = [];
  const origin = new URL(baseURL).origin;
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", message => {
    if (["error", "warning"].includes(message.type())) problems.push(message.text());
  });
  page.on("request", outgoing => {
    if (new URL(outgoing.url()).origin !== origin) problems.push(`Outside the lab: ${outgoing.url()}`);
  });
  return problems;
}

async function proveLayouts(page: Page, evidence: Locator, label: string, info: TestInfo) {
  for (const [width, height, theme] of layouts) {
    await page.setViewportSize({ width, height });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme === "light" ? "Light" : "Dark", exact: true }).press("Space");
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    await expect(evidence).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth), `${label} ${width} ${theme}`).toBe(width);
    await evidence.screenshot({ path: info.outputPath(`${label}-${width}-${theme}.png`), animations: "disabled" });
  }
}

async function train(request: APIRequestContext) {
  const corpus = Array.from({ length: 36 }, (_, index) =>
    `Return desk notice ${index}. The green tray stays by the red door. This station opens at sixteen thirty.`).join("\n");
  const dataset = await request.post("/api/datasets", { data: { name: "Authored desk practice", sources: [{ type: "text", title: "Return notices", text: corpus }] } });
  expect(dataset.ok(), await dataset.text()).toBeTruthy();
  const { id: datasetId } = await dataset.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${datasetId}`)).json()).status).toBe("ready");
  const tokeniser = await request.post("/api/tokenisers", { data: { dataset_id: datasetId, type: "char" } });
  expect(tokeniser.ok(), await tokeniser.text()).toBeTruthy();
  const { id: tokeniserId } = await tokeniser.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniserId}`)).json()).status).toBe("ready");
  const run = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: datasetId, tokeniser_id: tokeniserId, device: "cpu", n_layer: 1, n_head: 1, n_embd: 16, block_size: 16,
    batch_size: 2, dropout: 0, steps: 3, checkpoint_interval: 3, eval_interval: 3, learning_rate: 0.003,
    weight_decay: 0.1, grad_clip: 0.07, sampling: "random", sample_prompt: "The green tray", warmup_steps: 2, seed: 71, save_initial: true,
  } } });
  expect(run.ok(), await run.text()).toBeTruthy();
  const { id } = await run.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${id}`)).json()).status).toBe("finished");
  return id as string;
}

function runPython(file: string, args: string[]) {
  return execFileSync(python, [file, ...args], { cwd: server, env: { ...process.env, PYTHONPATH: server, MODELLAB_THREADS: "1" }, encoding: "utf8" });
}

async function runSnippet(page: Page, toggle: Locator, name: string, dir: string) {
  const outgoing = page.waitForResponse(response => new URL(response.url()).pathname === `/api/snippets/${name}`);
  await toggle.press("Enter");
  const response = await outgoing;
  expect(response.ok(), await response.text()).toBeTruthy();
  const { code } = await response.json();
  const path = resolve(mkdtempSync(resolve(dir, "example-")), `${name}.py`);
  writeFileSync(path, code);
  return { file: path, request: response.request().postDataJSON(), output: runPython(path, []) };
}

test("opens the real neuron index and executes the programmes from Explore's A and B checkpoints", async ({ page, request, context, baseURL }, info) => {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const problems = health(page, baseURL!);
  const writes: string[] = [];
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (outgoing.method() === "POST" && (path.endsWith("/neurons/build") || path.startsWith("/api/snippets/"))) writes.push(path);
  });
  await context.route(url => url.origin !== new URL(baseURL!).origin, route => route.abort("blockedbyclient"));
  const run = await train(request);
  const route = `/explore?run=${run}&step=0&text=The%20green%20tray&pos=4`;
  await page.goto(`${route}&panel=neurons`);
  await expect(page).toHaveTitle(/Model lab/);
  const neurons = page.getByRole("region", { name: "Neurons" });
  const help = neurons.getByRole("button", { name: "Help with the neuron index" });
  const index = `/api/runs/${run}/neurons`;
  await help.press("Enter");
  const explanation = neurons.getByRole("region", { name: "About the neuron index" });
  await expect(explanation).toContainText("sampled training passages");
  await expect(explanation).toContainText("chosen prompt token");
  expect(writes).toEqual([]);
  expect((await (await request.get(`${index}/status?step=0`)).json()).state).toBe("none");
  await proveLayouts(page, explanation, "neuron-index-help", info);
  await explanation.getByRole("link", { name: "Read the neuron index guide" }).press("Enter");
  await expect(page).toHaveURL(/\/guides\/concepts-neurons#read-the-neuron-index$/);
  await expect(page.getByRole("heading", { name: "Read the neuron index" })).toBeVisible();
  await page.goto(`${route}&panel=neurons`);
  await help.press("Enter");
  await help.press("Escape");
  await expect(help).toBeFocused();
  await neurons.getByRole("button", { name: "Build the index", exact: true }).press("Enter");
  await expect(neurons.getByRole("heading", { name: /Most active at token 5/ })).toBeVisible();
  expect(writes).toEqual([`${index}/build`]);
  const layer = await (await request.get(`${index}/layer?step=0&layer=0`)).json();
  expect(layer.tokens).toBeGreaterThan(0);
  const indexed = await (await request.get(`${index}?step=0&layer=0&neuron=0`)).json();
  expect(indexed.firing_rate).toBeCloseTo(layer.neurons[0].fires / layer.tokens, 4);
  const program = await runSnippet(page, neurons.getByRole("button", { name: "Reproduce prompt activations in Python" }), "neuron", data);
  expect(program.request).toMatchObject({ run_id: run, step: 0, position: 4, layer: 0 });
  expect(program.output).toMatch(/most active: \[\(\d+, -?\d+\.\d+\)/);
  expect(program.output).not.toMatch(/firing rate|passages/);

  await page.goto(`${route}&run2=${run}&step2=3&panel=compare`);
  const compare = page.getByRole("region", { name: "Compare", exact: true });
  const sideA = compare.getByRole("region", { name: /^A · .* at step 0$/ });
  const sideB = compare.getByRole("region", { name: /^B · .* at step 3$/ });
  await expect(sideA.getByRole("button", { name: "Reproduce A's odds in Python" })).toBeVisible();
  await expect(sideB.getByRole("button", { name: "Reproduce B's odds in Python" })).toBeVisible();
  const a = await runSnippet(page, sideA.getByRole("button", { name: "Reproduce A's odds in Python" }), "odds", data);
  const b = await runSnippet(page, sideB.getByRole("button", { name: "Reproduce B's odds in Python" }), "odds", data);
  expect(a.request).toMatchObject({ step: 0, position: 4 });
  expect(b.request).toMatchObject({ ...a.request, step: 3 });
  expect(a.file).not.toBe(b.file);
  for (const [side, output] of [[sideA, a.output], [sideB, b.output]] as const) {
    const terminal = output.match(/^raw: \[\(\d+, .*?, (\d+\.\d+)\)/m)?.[1];
    expect(terminal).toBeDefined();
    const rendered = await side.getByRole("list", { name: /the likeliest next tokens$/ }).getByRole("listitem").first().locator(".bar-list__value").innerText();
    expect(Math.abs(parseFloat(rendered) - Number(terminal) * 100)).toBeLessThanOrEqual(0.501);
  }
  expect(a.output).not.toBe(b.output);
  await info.attach("explore-terminal-output", { contentType: "text/plain", body: `Index positions ${layer.tokens}, neuron 0 fires ${layer.neurons[0].fires}\n${program.output}\nA step 0\n${a.output}\nB step 3\n${b.output}` });
  await sideA.getByRole("button", { name: "Reproduce A's odds in Python" }).press("Enter");
  await sideB.getByRole("button", { name: "Reproduce B's odds in Python" }).press("Enter");
  await proveLayouts(page, compare.getByText(/each side its own temporary practice folder/), "compare-practice-folders", info);
  expect(problems).toEqual([]);
});

const fixture = `from pathlib import Path
import json, sys
from modellab.recorder.capture import CaptureStore

store = CaptureStore(Path(sys.argv[1]) / 'captures')
session = store.create(sys.argv[2], {'model': 'authored-fixture:local', 'source_revision': 'Authored fixture'})
request = json.dumps({'messages': [{'role': 'system', 'content': 'Use the manual.'}, {'role': 'user', 'content': 'Café hours?'}]}, ensure_ascii=False).encode()

def write(turn, question, path, payload, state, summary):
    session.begin(turn, question)
    connection = object()
    session.attach(connection)
    exchange = session.start_exchange(connection, 'POST', path, request)
    exchange.headers(200)
    exchange.write(payload)
    exchange.finish(state, None, summary)
    session.detach(connection)
    session.finish(turn, state)

first = b'{"message":{"content":"16:30"},"done":false}\\n'
last = b'{"done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":3}\\n'
write('one', 'Café hours?', '/api/chat', first + b' ' * 65536 + b'\\n' + last, 'complete',
      {'usage': {'prompt_eval_count': 12, 'eval_count': 3}, 'terminal_observed': True, 'stop_reason': 'stop'})
write('two', 'Continue?', '/v1/chat/completions', b'data: {"choices":[{"delta":{"content":"Half"}}]}\\n\\n', 'partial', {})
session.begin('three', 'Absent reading?')
session.finish('three', 'complete', {'message': {'state': 'nothing-found', 'blocks': [], 'sources': []}})
node = (Path(sys.argv[1]) / "captures" / sys.argv[2]).stat()
print(json.dumps({"history": store.list(), "capture_identity": [node.st_dev, node.st_ino]}))
`;

test("reads real Recorder capture files and follows the fixture-first guide without an Outpost session", async ({ page, context, baseURL }, info) => {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const sid = `authored-teaching-${randomUUID()}`;
  const captureRoot = resolve(data, "captures");
  const capture = resolve(captureRoot, sid);
  let captureIdentity: [number, number] | undefined;
  const problems = health(page, baseURL!);
  const mutations: string[] = [];
  const origin = new URL(baseURL!).origin;
  await context.route(url => url.origin !== origin, route => route.abort("blockedbyclient"));
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (outgoing.method() !== "GET" && path.startsWith("/api/recorder")) mutations.push(path);
  });
  try {
    const script = resolve(mkdtempSync(resolve(data, "recorder-test-")), "make-capture.py");
    writeFileSync(script, fixture, { mode: 0o600 });
    const { history, capture_identity } = JSON.parse(runPython(script, [data, sid]));
    captureIdentity = capture_identity;
    // Only setup status is supplied here, so the app never probes the user's model store.
    // The selected capture, messages and bodies are read through the actual lab endpoints.
    await context.route(url => url.origin === origin && url.pathname === "/api/recorder", route => {
      expect(route.request().method()).toBe("GET");
      return route.fulfill({ json: { setup: { source_revision: "Authored fixture", capture_root: resolve(data, "captures"),
        prepared: {}, missing_prepared_assets: ["outpost", "helper"] }, runtime: { state: "stopped", session_id: null },
      history, operation: null } });
    });

    await page.goto("/recorder?view=ask");
    const askGuide = page.getByRole("link", { name: "Run a question from a terminal" });
    await expect(askGuide).toBeVisible();
    await askGuide.press("Enter");
    await expect(page).toHaveURL(/\/guides\/outpost-recorder#run-a-question-from-a-terminal$/);
    await expect(page.getByRole("heading", { name: "Run a question from a terminal" })).toBeVisible();

    await page.goto(`/recorder?session=${sid}&turn=one&stage=messages`);
    await expect(page).toHaveTitle(/Model lab/);
    await page.locator("summary").filter({ hasText: "Message 1 · system" }).press("Enter");
    await expect(page.getByText("Use the manual.", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: /Supplied passages/ }).press("Enter");
    await expect(page.getByText(/No unique passage pack could be classified/)).toBeVisible();
    await page.getByRole("button", { name: /Ollama exchanges/ }).press("Enter");
    await expect(page.getByText(/Only complete events in this preview/)).toBeVisible();
    await page.getByText(/Raw response body/).press("Enter");
    await expect(page.getByRole("link", { name: "Download exact response bytes" })).toHaveAttribute("href", /\/response\?download=true$/);
    const guide = page.getByRole("link", { name: "Check one native exchange from its saved bodies" });
    await proveLayouts(page, guide.locator(".."), "recorder-native-body-pair", info);
    await guide.press("Enter");
    await expect(page).toHaveURL(/\/guides\/outpost-recorder#check-one-native-exchange-from-its-saved-bodies$/);
    await expect(page.getByRole("heading", { name: "Check one native exchange from its saved bodies" })).toBeVisible();

    await page.goto(`/recorder?session=${sid}&turn=two&stage=rounds`);
    await expect(page.getByText(/uses the compatibility format/)).toBeVisible();
    await expect(page.getByRole("link", { name: "Practise with the authored native body pair" })).toBeVisible();
    await page.getByRole("combobox", { name: "Recorded turn", exact: true }).selectOption("three");
    await page.getByRole("button", { name: /Outpost answer/ }).press("Enter");
    await expect(page.getByText(/Zero recorded generation exchanges/)).toBeVisible();
    await expect(page.getByText(/It made zero model calls/)).toBeVisible();
    expect(mutations).toEqual([]);
    expect(problems).toEqual([]);
  } finally {
    // This offline fixture owns no runtime pairing or other capture session.
    assertDisposableDataDir(data);
    if (captureIdentity) {
      if (await realpath(captureRoot) !== captureRoot) throw new Error("Capture root changed before fixture cleanup");
      const node = await lstat(capture);
      if (!node.isDirectory() || node.dev !== captureIdentity[0] || node.ino !== captureIdentity[1]) {
        throw new Error("Authored capture identity changed; preserve it for review");
      }
      await rm(capture, { recursive: true });
    }
  }
});
