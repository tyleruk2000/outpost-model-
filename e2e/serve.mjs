/**
 * The suite's server: runs the lab's server on the suite's temporary data folder and,
 * once the server has stopped, removes that folder.
 *
 * Playwright stops it with SIGINT to the whole process group, so the server gets the
 * signal itself; this process only waits for it to finish, then cleans up. (Playwright's
 * globalTeardown would run before the server stops, while it may still be writing.)
 */

import { execFileSync, spawn } from "node:child_process";
import { rmSync } from "node:fs";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { e2ePort } from "./e2e-port.mjs";

const dataDir = assertDisposableDataDir(process.env.MODELLAB_DATA);
// The lab's server would fall back to the owner's port 8321 if PORT were empty: refuse first.
e2ePort(process.env.PORT, () => { throw new Error("PORT is empty: the suite's server needs the spare port playwright.config.ts chose."); }, "PORT");
if (process.env.MODELLAB_E2E_RETENTION === "1") {
  execFileSync("../server/.venv/bin/python", ["-c",
    "from pathlib import Path; from modellab.retention_admission import enrol; import sys; enrol(Path(sys.argv[1]))",
    dataDir], { stdio: "inherit" });
}
const server = spawn("../server/.venv/bin/python", ["-m", "modellab"], { stdio: "inherit" });

// Ctrl-C reaches the server directly; forwarding it would count as a second Ctrl-C,
// which makes the server force-quit. A SIGTERM sent to this process alone is passed on.
process.on("SIGINT", () => {});
process.on("SIGTERM", () => server.kill("SIGTERM"));

server.on("exit", (code) => {
  // Check the same directory identity again before removing the test data.
  rmSync(assertDisposableDataDir(dataDir), { recursive: true, force: true });
  process.exit(code ?? 1);
});
