// Run after building the web app and preparing the local CPU image.
// MODELLAB_CODING_MAIN_E2E=1 uses a fresh main app, journal and data directory.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile, rm } from "node:fs/promises";
import { createServer } from "node:net";
import { join } from "node:path";
import { initialiseDisposableDataDir, assertDisposableDataDir } from "./disposable-data.mjs";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const root = fileURLToPath(new URL("../", import.meta.url));
const source = await readFile(new URL("../examples/coding-laboratory/tiny_model.py", import.meta.url), "utf8");
const main = process.env.MODELLAB_CODING_MAIN_E2E === "1";
const data = initialiseDisposableDataDir();
const host = process.env.MODELLAB_CODING_E2E_LAN_IP || "127.0.0.1";
const reservation = createServer();
reservation.listen(0, host);
await once(reservation, "listening");
const port = reservation.address().port;
await new Promise(resolve => reservation.close(resolve));
const origin = "http://" + host + ":" + port;
const lan = main && host !== "127.0.0.1";
const env = { ...process.env, PORT: String(port), MODELLAB_DATA: join(data, "lab"),
  MODELLAB_NETWORK: lan ? "1" : "0", MODELLAB_BIND: host, MODELLAB_HOSTS: host, MODELLAB_ROOTS: data,
  MODELLAB_REQUIRE_ACCESS_TOKEN: "0", MODELLAB_CODING_RUNNER: "1", MODELLAB_THREADS: "1",
  MODELLAB_CODING_RUNNER_LAN_ORIGIN: lan ? origin : "", MODELLAB_CODING_RUNNER_LAN_PEERS: lan ? host : "",
  MODELLAB_CODING_RUNNER_STATE: join(data, "journal") };
const launcher = spawn("server/.venv/bin/python", ["-m", main ? "modellab" : "modellab.coding_laboratory.helper"], {
  cwd: root, stdio: ["ignore", "pipe", "inherit"], env,
});
const stopped = once(launcher, "exit");
let browser;

try {
  const addressAndKey = await new Promise((resolve, reject) => {
    let output = "";
    const timer = setTimeout(() => reject(Error("The local launcher did not become ready.")), 15000);
    launcher.stdout.on("data", chunk => {
      output += chunk;
      const match = /Open (http:\/\/127\.0\.0\.1:\d+\/coding-lab.html)\s+Local session key: ([\w-]+)\n/.exec(output);
      const mainKey = /Coding runner key: ([\w-]+)\n/.exec(output);
      if (main && mainKey) { clearTimeout(timer); resolve([origin + "/coding-laboratory", mainKey[1]]); }
      if (!main && match) { clearTimeout(timer); resolve([match[1], match[2]]); }
    });
    launcher.once("exit", () => { clearTimeout(timer); reject(Error("The local launcher exited.")); });
  });
  const [url, key] = addressAndKey;
  const start = Date.now();
  while (Date.now() - start < 15000) {
    try { if ((await fetch(url)).ok) break; } catch {}
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  browser = await chromium.launch();
  for (const [width, colorScheme] of [[1440, "light"], [390, "dark"], [1440, "dark"], [390, "light"]]) {
    const page = await browser.newPage({ viewport: { width, height: 900 }, colorScheme });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route => new URL(route.request().url()).origin === new URL(url).origin
      ? route.continue() : route.abort());
    await page.goto(url);
    await page.getByLabel("Local session key").fill(key);
    await page.getByRole("button", { name: "Unlock runner" }).click();

    // Type into CodeMirror's actual contenteditable, then set a keyboard-accessible breakpoint.
    const editor = page.getByRole("textbox", { name: "Experiment Python source" });
    const changedSource = source.replace("rate = 0.2", "rate = 0.0");
    await editor.fill(changedSource);
    const breakLine = changedSource.split("\n").findIndex(text => text.startsWith("change =")) + 1;
    await page.getByLabel("Breakpoint line").fill(String(breakLine));
    await page.getByRole("button", { name: "Toggle breakpoint" }).press("Enter");
    await page.getByRole("button", { name: "Debug Python" }).click();
    await page.getByText(/Paused before line/).waitFor();
    await page.getByRole("button", { name: "Continue" }).click();
    await page.getByText("Paused before line " + breakLine + " in <module>.").waitFor();
    assert.equal(await page.locator(".coding-locals dt").filter({ hasText: /^gradient$/ }).count(), 1);
    await page.getByRole("button", { name: "Step over" }).press("Enter");
    const change = page.locator(".coding-locals > div").filter({ has: page.getByText("change", { exact: true }) });
    await change.waitFor();
    assert.deepEqual(JSON.parse(await change.locator("pre").innerText()), Array(16).fill(0));
    if (process.env.MODELLAB_CODING_SCREENSHOTS === "1") {
      await page.getByRole("heading", { name: "Python debugger" }).scrollIntoViewIfNeeded();
      await page.screenshot({ path: root + "docs/screenshots/coding-lab-" + width + "-" + colorScheme + ".png" });
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.getByRole("button", { name: "Continue" }).click();
    await page.getByText("Python finished.").waitFor();
    assert.match(await page.locator(".coding-output").innerText(), /Largest embedding change: 0\.0/);
    await page.getByRole("button", { name: "Debug Python" }).click();
    await page.getByText(/Paused before line/).waitFor();
    await page.getByRole("button", { name: "Stop", exact: true }).press("Enter");
    await page.getByText("Python stopped.").waitFor();
    assert.deepEqual(errors, []);
    await page.close();
    console.log("Verified edited source, breakpoint, step, 16 changed-weight cells and output at", width, colorScheme);
  }
} finally {
  await browser?.close();
  launcher.kill("SIGINT");
  await stopped;
  await rm(assertDisposableDataDir(data), { recursive: true });
}
