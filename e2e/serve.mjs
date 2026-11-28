/**
 * The suite's server: runs the lab's server on the suite's temporary data folder and,
 * once the server has stopped, removes that folder.
 *
 * Playwright stops it with SIGINT to the whole process group, so the server gets the
 * signal itself; this process only waits for it to finish, then cleans up. (Playwright's
 * globalTeardown would run before the server stops, while it may still be writing.)
 */

import { spawn } from "node:child_process";
import { rmSync } from "node:fs";
import { basename } from "node:path";

const dataDir = process.env.MODELLAB_DATA ?? "";
const server = spawn("../server/.venv/bin/python", ["-m", "modellab"], { stdio: "inherit" });

// Ctrl-C reaches the server directly; forwarding it would count as a second Ctrl-C,
// which makes the server force-quit. A SIGTERM sent to this process alone is passed on.
process.on("SIGINT", () => {});
process.on("SIGTERM", () => server.kill("SIGTERM"));

server.on("exit", (code) => {
  // Only ever the folder the config made, never a person's own data folder.
  if (basename(dataDir).startsWith("modellab-e2e-")) rmSync(dataDir, { recursive: true, force: true });
  process.exit(code ?? 1);
});
