/** Opt-in real network-mode check. Build the web app first, then run node e2e/network-mode.mjs. */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, mkdir, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { networkInterfaces, tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const repo = fileURLToPath(new URL("../", import.meta.url));
const address = Object.values(networkInterfaces()).flat().find(entry => entry?.family === "IPv4" && !entry.internal)?.address;
assert.ok(address, "This check needs a non-loopback IPv4 address on the computer.");
const listener = createServer();
listener.listen(0, address);
await once(listener, "listening");
const { port } = listener.address();
await new Promise(resolve => listener.close(resolve));
const base = `http://${address}:${port}`;
const scratch = await mkdtemp(join(tmpdir(), "modellab-network-"));
let server;
let closed;
let browser;

async function tabTo(page, control) {
  await control.waitFor();
  for (let tabs = 0; tabs < 40; tabs++) {
    if (await control.evaluate(node => node === document.activeElement)) return;
    await page.keyboard.press("Tab");
  }
  assert.fail(`Could not reach ${control} by tabbing.`);
}

try {
  const fixtures = await realpath(scratch);
  const data = join(fixtures, "lab");
  const root = join(fixtures, "shared");
  const child = join(root, "stories");
  const sentence = "A bird perched on the garden wall.";
  await mkdir(child, { recursive: true });
  await writeFile(join(child, "story.txt"), `${sentence} `.repeat(100));
  server = spawn(join(repo, "server/.venv/bin/python"), ["-m", "modellab"], {
    cwd: join(repo, "server"),
    env: { ...process.env, PORT: String(port), MODELLAB_DATA: data, MODELLAB_NETWORK: "1",
      MODELLAB_BIND: address, MODELLAB_HOSTS: address, MODELLAB_ROOTS: root, MODELLAB_THREADS: "1" },
    stdio: ["ignore", "ignore", "pipe"], // The first terminal message contains the disposable token.
  });
  let shutdownComplete = false;
  server.stderr.on("data", chunk => {
    if (chunk.toString().includes("Application shutdown complete")) shutdownComplete = true;
  });
  // `spawn` rejects on launch failure. `close` still arrives then, after pipe cleanup.
  closed = new Promise(resolve => server.once("close", (code, signal) => resolve({ code, signal })));
  await once(server, "spawn");
  let status;
  for (let tries = 0; tries < 160; tries++) {
    status = await fetch(base + "/api/system").then(r => r.status).catch(() => 0);
    if (status || server.exitCode !== null) break;
    await delay(100);
  }
  assert.equal(status, 401, "The remote address must require sign-in.");
  const secret = (await readFile(join(data, "access-token"), "utf8")).trim();
  browser = await chromium.launch({ args: ["--no-proxy-server"] });
  for (const theme of ["light", "dark"]) {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 }, colorScheme: theme });
    const unexpected = [];
    const pageErrors = [];
    page.on("pageerror", error => pageErrors.push(error.message));
    await page.route("**/*", route => {
      if (new URL(route.request().url()).origin === base) return route.continue();
      unexpected.push(route.request().url());
      return route.abort();
    });
    await page.goto(base + "/datasets", { waitUntil: "domcontentloaded" });
    assert.equal(await page.title(), "Model lab");
    const field = page.getByLabel("Access token");
    await field.waitFor();
    assert.equal(await field.evaluate(node => node === document.activeElement), true);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.keyboard.insertText(secret);
    const stream = page.waitForResponse(r => r.url() === base + "/api/events" && r.status() === 200);
    await page.keyboard.press("Enter");
    await stream;
    await page.getByText("Network mode", { exact: true }).waitFor();
    assert.equal(new URL(page.url()).pathname, "/datasets");
    await tabTo(page, page.getByRole("button", { name: "New dataset" }).first());
    await page.keyboard.press("Enter");
    const shared = page.getByLabel("Shared folder");
    await tabTo(page, shared);
    assert.ok((await shared.locator("option").allTextContents()).includes(root));
    // Native select type-ahead chooses the entry by its displayed text.
    await page.keyboard.press("/");
    assert.equal(await shared.inputValue(), root, "The keyboard selected the shared root.");
    const folder = page.getByLabel("Subfolder");
    const currentFolder = page.getByText(/^Current folder/);
    await folder.waitFor();
    await page.keyboard.press("Tab");
    assert.equal(await folder.evaluate(node => node === document.activeElement), true);
    await page.keyboard.press("s");
    await page.getByText("This folder has no subfolders.").waitFor();
    assert.equal(await currentFolder.evaluate(node => node === document.activeElement), true);
    const up = page.getByRole("button", { name: "Up one folder" });
    await page.keyboard.press("Tab");
    assert.equal(await up.evaluate(node => node === document.activeElement), true);
    await page.keyboard.press("Enter");
    await folder.waitFor();
    assert.equal(await currentFolder.evaluate(node => node === document.activeElement), true);
    await page.keyboard.press("Tab");
    assert.equal(await folder.evaluate(node => node === document.activeElement), true);
    await page.keyboard.press("s");
    await page.getByText("This folder has no subfolders.").waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await tabTo(page, page.getByRole("button", { name: "Add source", exact: true }));
    await page.keyboard.press("Enter");
    const name = "Network stories " + theme;
    await tabTo(page, page.getByLabel("Name", { exact: true }));
    await page.keyboard.insertText(name);
    await tabTo(page, page.getByRole("button", { name: "Make dataset" }));
    await page.keyboard.press("Enter");
    const datasetLink = page.getByRole("link", { name, exact: true });
    await tabTo(page, datasetLink);
    await page.keyboard.press("Enter");
    await page.getByRole("heading", { name, exact: true }).waitFor();
    await page.getByRole("main").getByText("Ready", { exact: true }).waitFor();
    const preview = page.getByRole("region", { name: "The start of the text" });
    assert.ok((await preview.locator("pre").innerText()).startsWith(sentence));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await tabTo(page, page.getByRole("link", { name: "Settings", exact: true }));
    await page.keyboard.press("Enter");
    await page.getByText(base + "/v1", { exact: true }).waitFor();
    assert.equal(await page.getByText(`http://127.0.0.1:${port}/v1`, { exact: true }).count(), 0);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.deepEqual(unexpected, []);
    assert.deepEqual(pageErrors, []);
    console.log(`${theme}: signed in, received live events, navigated by keyboard, verified ready dataset text and saw the network API address at 390 px.`);
    if (theme === "light") await page.close();
  }
  const start = performance.now();
  server.kill("SIGTERM"); // The second browser still holds its event stream open.
  const result = await Promise.race([closed, delay(10000, null, { ref: false })]);
  assert.ok(result, "The server took more than ten seconds to stop.");
  assert.ok(shutdownComplete, "Application cleanup must finish.");
  console.log(`SIGTERM with the browser stream open: clean shutdown in ${Math.round(performance.now() - start)} ms.`);
} finally {
  try {
    await browser?.close();
  } finally {
    try {
      if (server?.pid && server.exitCode === null && server.signalCode === null) server.kill("SIGKILL");
      await closed;
    } finally {
      await rm(scratch, { recursive: true, force: true });
    }
  }
}
