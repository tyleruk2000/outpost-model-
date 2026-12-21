/**
 * A second lab for the fleet specs: a real Model lab with fleet access on, on a spare
 * loopback port and its own new private temporary data folder, acting as a machine for
 * the suite's lab (the control lab). A minimal start of the plan's task 14 helper: it
 * starts, stops and restarts one machine lab; the fake machine is task 14's to add.
 *
 * Never on 8321 or 8399 (`e2e-port.mjs`), never on the owner's data: the folder is made
 * here under the system's temporary folder and removed by `remove()`.
 */

import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { e2ePort } from "./e2e-port.mjs";

const server = fileURLToPath(new URL("../server/", import.meta.url));

async function sparePort() {
  const listener = createServer();
  listener.listen(0, "127.0.0.1");
  await once(listener, "listening");
  const { port } = listener.address();
  await new Promise(resolve => listener.close(resolve));
  return port;
}

/**
 * Start a machine lab. Returns its `address`, `dataDir`, the start-up lines it printed
 * (`lines()`), its key as the file holds it (`keyFile()`, with its newline), and
 * `stop()`, `start()` (again, on the same folder and port) and `remove()`.
 */
export async function startMachineLab() {
  const port = e2ePort(String(await sparePort()), () => { throw new Error("no spare port"); }, "machine port");
  const dataDir = join(mkdtempSync(join(realpathSync(tmpdir()), "modellab-e2e-machine-")), "data");
  const folder = join(dataDir, "..");
  let child = null;
  let output = "";

  async function start() {
    output = "";
    child = spawn(join(server, ".venv/bin/python"), ["-m", "modellab"], {
      cwd: server,
      env: { ...process.env, PORT: port, MODELLAB_DATA: dataDir, MODELLAB_THREADS: "1", MODELLAB_FLEET_PEER: "1",
        MODELLAB_NETWORK: "0" },
      stdio: ["ignore", "pipe", "pipe"],
    });
    child.stdout.on("data", chunk => { output += chunk.toString(); });
    child.stderr.on("data", () => undefined);
    for (let tries = 0; tries < 300; tries++) {
      const status = await fetch(`http://127.0.0.1:${port}/api/system`).then(answer => answer.status, () => 0);
      if (status === 200) return;
      if (child.exitCode !== null) throw new Error(`The machine lab stopped at start:\n${output}`);
      await delay(100);
    }
    throw new Error("The machine lab did not answer within 30 s.");
  }

  async function stop() {
    if (!child || child.exitCode !== null) return;
    const exited = once(child, "exit");
    child.kill("SIGTERM");
    await Promise.race([exited, delay(15_000).then(() => child.kill("SIGKILL"))]);
  }

  await start();
  return {
    address: `http://127.0.0.1:${port}`,
    dataDir,
    lines: () => output,
    keyFile: () => readFileSync(join(dataDir, "fleet-key"), "utf8"),
    start,
    stop,
    async remove() {
      await stop();
      rmSync(folder, { recursive: true, force: true });
    },
  };
}
