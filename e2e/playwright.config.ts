/**
 * The end-to-end suite: the built lab, served by its own server on a spare port and
 * a temporary data folder, driven by the Chromium already installed on this machine.
 *
 * Run it with `pnpm --dir e2e exec playwright test --trace off` (or `pnpm --dir e2e test`).
 * It builds the web app first, so it always tests the current code. It needs the
 * server's environment (`cd server && uv sync`) and the web app's packages
 * (`cd web && pnpm install`).
 */

import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { defineConfig, devices } from "@playwright/test";

// The config is read again in each worker; these keep one port and one data folder
// for the whole run by passing the first choice on through the environment.
process.env.MODELLAB_E2E_DATA ??= mkdtempSync(join(tmpdir(), "modellab-e2e-"));
process.env.MODELLAB_E2E_PORT ??= execFileSync(process.execPath, [
  "-e",
  // Ask the system for a free port, then let it go for the server to take.
  "const s = require('node:net').createServer(); s.listen(0, '127.0.0.1', () => { console.log(s.address().port); s.close(); });",
])
  .toString()
  .trim();

const port = process.env.MODELLAB_E2E_PORT;
const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: ".",
  // One server and one training run at a time, so the tests run one after another.
  workers: 1,
  fullyParallel: false,
  forbidOnly: true,
  retries: 0,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: "list",
  use: {
    baseURL,
    headless: true,
    trace: "off",
    serviceWorkers: "block",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    // serve.mjs runs the server and removes the data folder once it has stopped.
    command: "pnpm --dir ../web build && exec node serve.mjs",
    url: `${baseURL}/api/system`,
    // One PyTorch thread: the tiny model gains nothing from more, and with more a busy
    // machine slows each small step badly as the threads wait for one another.
    env: { PORT: port, MODELLAB_DATA: process.env.MODELLAB_E2E_DATA, OMP_NUM_THREADS: "1" },
    reuseExistingServer: false,
    timeout: 120_000,
    // What Ctrl-C sends. A run still training saves a checkpoint first; past this the
    // server is killed, and its temporary data folder is left behind.
    gracefulShutdown: { signal: "SIGINT", timeout: 30_000 },
    stdout: "ignore",
    stderr: "pipe",
  },
});
