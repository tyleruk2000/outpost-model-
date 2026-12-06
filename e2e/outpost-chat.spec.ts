import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type Locator } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

/**
 * Outpost chat through the lab, on the real server and real capture files: the context view and
 * freezing turns into a case set. No Outpost, Docker or Ollama process is started: the model
 * list and the comparison are answered in the browser from an authored record, and the context
 * view is checked in whichever state this machine's Ollama model folder gives it.
 */
const python = resolve("../server/.venv/bin/python");
const server = resolve("../server");
const seed = `
import json, sys
from pathlib import Path
from modellab.recorder.capture import CaptureStore
fixtures = Path(sys.argv[2]) / "tests" / "fixtures" / "outpost_chat"
store = CaptureStore(Path(sys.argv[1]) / "captures")
if (Path(sys.argv[1]) / "captures" / "outpost-chat-e2e").exists():
    sys.exit(0)  # The other layout's run already wrote it.
session = store.create("outpost-chat-e2e", {"model": "qwen3:0.6b", "source_revision": "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92"})
for tid, question, name in [("desk", "When does the return desk open on Fridays?", "grounded_request"),
                            ("tools", "How many tools can a member borrow?", "tool_round_request")]:
    session.begin(tid, question)
    connection = object()
    session.attach(connection)
    exchange = session.start_exchange(connection, "POST", "/api/chat", (fixtures / f"{name}.json").read_bytes())
    exchange.headers(200)
    exchange.write(b'{"message":{"content":"Authored reply [1]."},"done":false}\\n{"done":true,"done_reason":"stop","prompt_eval_count":555,"eval_count":5}\\n')
    exchange.finish("complete", None, {"usage": {"prompt_eval_count": 555, "eval_count": 5}, "terminal_observed": True, "stop_reason": "stop"})
    session.detach(connection)
    session.finish(tid, "complete")
`;

for (const [width, theme] of [[1440, "light"], [390, "dark"]] as const) {
  test(`context view and case sets from real capture files at ${width}px in ${theme}`, async ({ page, context, baseURL }) => {
    const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
    const script = resolve(mkdtempSync(resolve(data, "outpost-chat-")), "seed.py");
    writeFileSync(script, seed);
    execFileSync(python, [script, data, server], { cwd: server, env: { ...process.env, PYTHONPATH: server }, encoding: "utf8" });
    const origin = new URL(baseURL!).origin;
    const problems: string[] = [];
    page.on("pageerror", error => problems.push(error.message));
    page.on("console", message => { if (message.type() === "error") problems.push(message.text()); });
    await context.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
    const models = { address: "http://127.0.0.1:11434", version: "authored", models: [
      { name: "qwen3:0.6b", digest: "a".repeat(64), size: 522653767, parameter_size: "751.63M", quantization: "Q4_K_M", family: "qwen3" },
      { name: "qwen3:1.7b", digest: "b".repeat(64), size: 1359293444, parameter_size: "2.03B", quantization: "Q4_K_M", family: "qwen3" }] };
    await context.route(url => url.pathname === "/api/outpost-chat/models", route => route.fulfill({ json: models }));
    let started: unknown = null;
    await context.route(url => /\/api\/outpost-chat\/sets\/[0-9a-f]+\/runs$/.test(url.pathname), route => {
      started = route.request().postDataJSON();
      return route.fulfill({ status: 403, json: { error: { code: "ollama_local_only", message: "Ollama generation requires local-only configuration.",
        hint: "Disable cloud features in your daemon and set MODELLAB_OLLAMA_LOCAL_ONLY=1 before starting the lab." } } });
    });
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(selected => localStorage.setItem("modellab.theme", selected), theme);
    const main = page.getByRole("main");
    const press = async (locator: Locator, key = "Enter") => { await expect(locator).toBeEnabled(); await locator.focus(); await locator.press(key); };
    const fit = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

    await page.goto("/recorder?view=captures&session=outpost-chat-e2e&turn=desk");
    await press(main.getByRole("button", { name: "6. What was in the context", exact: true }));
    const view = main.getByRole("region", { name: "What was in the context" });
    await expect(view.getByText(/Reported by Ollama|Ollama’s own total/).first()).toBeVisible();
    await expect(view.getByRole("table", { name: "Parts of the context, in the order they appear in the request" })).toBeVisible();
    const passage = view.getByRole("button", { name: "Passage [1] · Morrow tool library, Return desk", exact: true });
    await press(passage);
    const heading = view.getByRole("heading", { name: "Passage [1] · Morrow tool library, Return desk", exact: true });
    await expect(heading).toBeFocused();
    await expect(view.getByLabel("Exact text of Passage [1] · Morrow tool library, Return desk", { exact: true })).toContainText("16:30 on Fridays");
    await fit();

    await press(main.getByRole("navigation", { name: "Recorder views" }).getByRole("link", { name: "Compare models", exact: true }));
    await expect(main.getByRole("heading", { name: "Compare models on Outpost’s questions" })).toBeVisible();
    await main.getByRole("combobox", { name: "Recorded session", exact: true }).selectOption("outpost-chat-e2e");
    const turn = main.getByRole("checkbox", { name: "Freeze turn Turn 1 · When does the return desk open on Fridays? · complete", exact: true });
    await press(turn, "Space");
    await expect(turn).toBeChecked();
    await press(main.getByRole("button", { name: "Freeze into a case set", exact: true }));
    await expect(main.getByRole("heading", { name: "Case sets", exact: true })).toBeFocused();
    await expect(main.getByRole("table", { name: /^Cases in “Recorded Outpost questions”$/ })).toBeVisible();
    await press(main.getByRole("button", { name: "Find installed models", exact: true }));
    await press(main.getByRole("checkbox", { name: "Compare model qwen3:0.6b", exact: true }), "Space");
    await press(main.getByRole("checkbox", { name: "Compare model qwen3:1.7b", exact: true }), "Space");
    await press(main.getByRole("button", { name: "Run comparison", exact: true }));
    await expect(main.getByText("Ollama generation requires local-only configuration.")).toBeVisible();
    expect(started).toEqual({ models: ["qwen3:0.6b", "qwen3:1.7b"] });
    await fit();
    expect(problems.filter(text => !text.includes("403"))).toEqual([]);
  });
}
