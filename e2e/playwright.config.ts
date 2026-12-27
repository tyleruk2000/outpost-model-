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
import { defineConfig, devices } from "@playwright/test";
import { initialiseDisposableDataDir } from "./disposable-data.mjs";
import { e2ePort } from "./e2e-port.mjs";

// Workers reload the config and share the runner's fresh data folder and port.
const dataDir = initialiseDisposableDataDir();
// Unset or empty: a spare port. Never 8321 or 8399, never one it cannot read (e2e-port.mjs).
process.env.MODELLAB_E2E_PORT = e2ePort(process.env.MODELLAB_E2E_PORT, () => execFileSync(process.execPath, [
  "-e",
  // Ask the system for a free port, then let it go for the server to take.
  "const s = require('node:net').createServer(); s.listen(0, '127.0.0.1', () => { console.log(s.address().port); s.close(); });",
])
  .toString()
  .trim());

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
    // One PyTorch thread, through the lab's own setting: the tiny model gains nothing
    // from more, and with more a busy machine slows each small step badly.
    // The Hub lesson's environment is named at a path that does not exist, so its step 3
    // reads "not installed" the same on the owner's Mac, where it may be installed, as on
    // Linux (where "not available on this computer" comes first).
    env: { PORT: port, MODELLAB_DATA: dataDir, MODELLAB_THREADS: "1", MODELLAB_HUB_MODELS_PYTHON: "/nonexistent/modellab-e2e/hub-models/python",
      // Train, Run elsewhere answers Cloudflare's requests with an in-process stand-in; the
      // server refuses this unless its data folder is this run's disposable one.
      MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE: "1" },
    reuseExistingServer: false,
    timeout: 120_000,
    // What Ctrl-C sends. A run still training saves a checkpoint first; past this the
    // server is killed, and its temporary data folder is left behind.
    gracefulShutdown: { signal: "SIGINT", timeout: 30_000 },
    stdout: "ignore",
    stderr: "pipe",
  },
});
