/**
 * Keeps a machine lab started by `fleet-processes.mjs` from outliving the spec that
 * started it. Usage (only from fleet-processes.mjs):
 *
 *   node fleet-watchdog.mjs <its temporary folder> <command> [arguments...]
 *
 * It is the leader of a process group of its own and starts the command in that group,
 * with the same standard output and error. Then:
 * - SIGTERM (the spec's `stop()`): the lab is asked to stop once (SIGTERM), killed after
 *   15 s if it has not, and this process exits after it; the folder stays, for `start()`.
 * - its standard input ends (the spec's process ended, even by SIGKILL): the same, and the
 *   folder is removed as well.
 * It exits only after the lab has, so once the group is empty nothing is left.
 */

import { spawn } from "node:child_process";
import { realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname } from "node:path";

const [folder, command, ...args] = process.argv.slice(2);
if (!folder || !command || dirname(folder) !== realpathSync(tmpdir()) || !basename(folder).startsWith("modellab-e2e-machine-")) {
  console.error("fleet-watchdog: the folder must be a modellab-e2e-machine- folder in the system's temporary folder.");
  process.exit(2);
}

const child = spawn(command, args, { stdio: ["ignore", "inherit", "inherit"] });
let removeFolder = false;
let stopping = false;

function stop(remove) {
  removeFolder ||= remove;
  if (stopping) return;
  stopping = true;
  if (child.exitCode === null && child.signalCode === null) child.kill("SIGTERM");
  setTimeout(() => child.kill("SIGKILL"), 15_000).unref();
}

process.on("SIGTERM", () => stop(false));
process.on("SIGINT", () => stop(false));
process.stdin.on("end", () => stop(true));
process.stdin.on("error", () => stop(true));
process.stdin.resume();

child.on("exit", (code, signal) => {
  if (removeFolder) rmSync(folder, { recursive: true, force: true });
  process.exit(code ?? (signal ? 1 : 0));
});
