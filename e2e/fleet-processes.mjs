/**
 * Other machines for the fleet specs, as real processes the suite's lab (the control lab)
 * talks to over loopback:
 *
 * - `startMachineLab()`: a real Model lab with fleet access on, on a spare loopback port
 *   and its own new private temporary data folder. `exchanges()` lists the fleet requests
 *   it answered, read from its access log (the lab logs no query of a fleet request).
 * - `startFakeMachine()`: the fake machine of the server's tests
 *   (`server/tests/fleet_fake_peer.py`, through `fleet_fake_process.py`) with a new key
 *   and identity of its own, steered between exchanges (`mode`, `hello`, `rows`, ...).
 * - `startFakeOllama()`: the server tests' scripted stand-in for Ollama
 *   (`server/tests/fakes/ollama.py` answering with `evaluation_script.py`, through
 *   `ollama_fake_process.py`), steered the same way (`delay`, `chats`, `requests`). A lab
 *   started with `startMachineLab({ fleet: false, environment: { MODELLAB_OLLAMA_URL } })`
 *   sends it every model call, so a spec can drive a whole run without a real model and
 *   without changing the suite's own server, whose Ollama address other specs rely on.
 *
 * Never on 8321 or 8399 (`e2e-port.mjs`), never on the owner's data: every folder is made
 * here under the system's temporary folder and removed when its process stops.
 *
 * Nothing can be left running: each process leads a process group of its own, and
 * `stop()`, `remove()` and `stopAll()` end the whole group (SIGTERM, then SIGKILL after
 * 15 s) and wait until it is empty. If the spec's own process ends without them (a crash,
 * even SIGKILL), each process sees its standard input end: the fake machine exits and the
 * machine lab's watchdog (`fleet-watchdog.mjs`) stops the lab, and each removes its folder.
 */

import { execFileSync, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { once } from "node:events";
import { chmodSync, existsSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { e2ePort } from "./e2e-port.mjs";

const server = fileURLToPath(new URL("../server/", import.meta.url));
const python = join(server, ".venv/bin/python");
const watchdog = fileURLToPath(new URL("./fleet-watchdog.mjs", import.meta.url));

/** Every process group started here and not yet stopped, by its leader's pid. */
const running = new Map();
/** Every folder made here and not yet removed (a stopped machine lab keeps its own). */
const folders = new Set();

// The last resort when the spec's process exits normally or on an error: no waiting is
// possible here, so each group is killed outright and its folder removed here (a process
// killed outright cannot remove it). Playwright ends a worker this way after a test times
// out, without running the test's `finally`.
process.on("exit", () => {
  for (const pid of running.keys()) signalGroup(pid, "SIGKILL");
  for (const folder of folders) rmSync(folder, { recursive: true, force: true });
});

function signalGroup(pid, signal) {
  try {
    process.kill(-pid, signal);
    return true;
  } catch {
    return false;
  }
}

/** Whether any process of the group `pid` leads is still alive. */
export function groupAlive(pid) {
  try {
    process.kill(-pid, 0);
    return true;
  } catch (error) {
    return error.code === "EPERM";
  }
}

/** Whether the process `pid` is alive (and not a zombie). */
export function processAlive(pid) {
  try {
    const state = execFileSync("ps", ["-o", "stat=", "-p", String(pid)], { encoding: "utf8" }).trim();
    return state !== "" && !state.startsWith("Z");
  } catch {
    return false;
  }
}

/** `pid` and every process descended from it, alive now. */
export function processTree(pid) {
  const children = new Map();
  for (const line of execFileSync("ps", ["-A", "-o", "pid=,ppid="], { encoding: "utf8" }).split("\n")) {
    const [child, parent] = line.trim().split(/\s+/).map(Number);
    if (!child) continue;
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(child);
  }
  const tree = [pid];
  for (let index = 0; index < tree.length; index++) tree.push(...(children.get(tree[index]) ?? []));
  return tree;
}

/** End the group `pid` leads, gently first, and wait until none of it is left. */
async function stopGroup(child) {
  const pid = child.pid;
  if (pid === undefined) return;
  if (child.exitCode === null && child.signalCode === null) child.kill("SIGTERM");
  for (let waited = 0; groupAlive(pid); waited += 100) {
    if (waited === 15_000) signalGroup(pid, "SIGKILL");
    if (waited > 30_000) throw new Error(`Process group ${pid} would not end.`);
    await delay(100);
  }
  running.delete(pid);
}

/** Stop every process started here. For `afterAll`; safe to call twice. */
export async function stopAll() {
  await Promise.all([...running.values()].map(entry => entry.remove()));
}

async function sparePort() {
  const listener = createServer();
  listener.listen(0, "127.0.0.1");
  await once(listener, "listening");
  const { port } = listener.address();
  await new Promise(resolve => listener.close(resolve));
  return port;
}

/** A port for a machine: `port` if given (8321 and 8399 refused), else a spare one. */
export async function machinePort(port) {
  const spare = port === undefined ? String(await sparePort()) : "";
  return e2ePort(port === undefined ? spare : String(port), () => { throw new Error("no spare port"); }, "machine port");
}

function newFolder(kind) {
  const folder = mkdtempSync(join(realpathSync(tmpdir()), `modellab-e2e-${kind}-`));
  if (dirname(folder) !== realpathSync(tmpdir()) || !basename(folder).startsWith(`modellab-e2e-${kind}-`)) {
    throw new Error("Not a temporary folder made for a fleet spec.");
  }
  folders.add(folder);
  return folder;
}

/** The environment of a machine: this one's, less every Model lab setting. */
function machineEnvironment(extra) {
  const environment = Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("MODELLAB_") && name !== "PORT"));
  return { ...environment, ...extra };
}

/**
 * Start a machine lab. Returns its `address`, `port`, `dataDir`, the start-up lines it
 * printed (`lines()`), its key as the file holds it (`keyFile()`, with its newline), the
 * fleet requests it answered (`exchanges()`, as "POST hello"), the pids of its process
 * tree (`pids()`), and `stop()`, `start()` (again, on the same folder and port) and
 * `remove()`. `port` is for the helper's own test of its refusals. With `fleet: false` the
 * lab has fleet access off and is ready once it answers; `environment` adds Model lab
 * settings to its own (such as `MODELLAB_OLLAMA_URL` at `startFakeOllama()`'s address).
 */
export async function startMachineLab({ port: wanted, fleet = true, environment = {} } = {}) {
  const port = await machinePort(wanted);
  const folder = newFolder("machine");
  const dataDir = join(folder, "data");
  let child = null;
  let output = "";
  let log = "";
  let entry;

  async function start() {
    output = "";
    child = spawn(process.execPath, [watchdog, folder, python, "-m", "modellab"], {
      cwd: server,
      env: machineEnvironment({ ...environment, PORT: port, MODELLAB_DATA: dataDir, MODELLAB_THREADS: "1",
        ...(fleet ? { MODELLAB_FLEET_PEER: "1" } : {}), MODELLAB_NETWORK: "0", MODELLAB_CODING_RUNNER: "0" }),
      stdio: ["pipe", "pipe", "pipe"],
      detached: true,
    });
    running.set(child.pid, entry);
    // Once the whole group has ended on its own, its id may be reused by another process
    // group: forget it, so the exit handler never signals a group that is not ours.
    const started = child;
    started.on("exit", () => { if (!groupAlive(started.pid)) running.delete(started.pid); });
    child.stdout.on("data", chunk => { output += chunk.toString(); log += chunk.toString(); });
    child.stderr.on("data", chunk => { log += chunk.toString(); });
    for (let tries = 0; tries < 600; tries++) {
      // Our own lab's exit is checked first: another process that took the spare port
      // between its choice and the lab's bind must never be taken for this machine.
      if (child.exitCode !== null) throw new Error(`The machine lab stopped at start:\n${log}`);
      const status = await fetch(`http://127.0.0.1:${port}/api/system`).then(answer => answer.status, () => 0);
      if (status === 200 && child.exitCode === null && (!fleet || existsSync(join(dataDir, "fleet-machine-id")))) return;
      await delay(100);
    }
    throw new Error("The machine lab did not answer within 60 s.");
  }

  async function stop() {
    if (child) await stopGroup(child);
  }

  async function remove() {
    try {
      await stop();
    } finally {
      rmSync(folder, { recursive: true, force: true });
      folders.delete(folder);
      if (child) running.delete(child.pid);
    }
  }

  entry = { remove };
  try {
    await start();
  } catch (error) {
    await remove();
    throw error;
  }
  return {
    address: `http://127.0.0.1:${port}`,
    port,
    folder,
    dataDir,
    lines: () => output,
    keyFile: () => readFileSync(join(dataDir, "fleet-key"), "utf8"),
    exchanges: () => [...log.matchAll(/"(GET|POST|PUT|DELETE) \/api\/fleet\/peer\/v1\/([^ ?"]*)[^"]*" \d{3}/g)]
      .map(match => `${match[1]} ${match[2]}`),
    pids: () => (child && groupAlive(child.pid) ? processTree(child.pid) : []),
    start,
    stop,
    remove,
  };
}

/**
 * Start one of the server tests' helper processes (`server/tests/<script>`), steered over
 * its standard input: `first` is its configuration line, which it answers with `{port}`.
 * Returns the `child`, its `port`, `command(body)` (one at a time, in turn; an `error`
 * answer throws) and `stop()`, which ends its group and then calls `cleanup`. `label`
 * names it in errors ("The fake machine").
 */
async function startSteered(script, { cwd, first, label, portLabel, cleanup = () => undefined }) {
  const child = spawn(python, [join(server, "tests", script)], {
    cwd,
    env: machineEnvironment({ PYTHONDONTWRITEBYTECODE: "1" }),
    stdio: ["pipe", "pipe", "pipe"],
    detached: true,
  });
  let errors = "";
  // A missing interpreter (no server/.venv) is said, not an uncaught 'error' that ends the worker.
  child.on("error", error => { errors += `${error}\n`; });
  child.stdin.on("error", () => undefined);
  child.stderr.on("data", chunk => { errors += chunk.toString(); });
  const answers = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  let queue = Promise.resolve();

  async function stop() {
    try {
      await stopGroup(child);
    } finally {
      cleanup();
      running.delete(child.pid);
    }
  }
  running.set(child.pid, { remove: stop });
  child.on("exit", () => { if (child.pid !== undefined && !groupAlive(child.pid)) running.delete(child.pid); });

  async function next() {
    const line = await Promise.race([
      answers.next(),
      delay(30_000).then(() => ({ timeout: true })),
    ]);
    if (line.timeout || line.done) throw new Error(`${label} did not answer.\n${errors}`);
    return JSON.parse(line.value);
  }

  /** One command, answered in turn (commands never overlap). */
  function command(body) {
    const answer = queue.then(async () => {
      child.stdin.write(`${JSON.stringify(body)}\n`);
      const reply = await next();
      if ("error" in reply) throw new Error(`${label} refused ${body.op}: ${reply.error}`);
      return reply.ok;
    });
    queue = answer.catch(() => undefined);
    return answer;
  }

  let port;
  try {
    child.stdin.write(`${JSON.stringify(first)}\n`);
    port = e2ePort(String((await next()).port), () => { throw new Error("no port"); }, portLabel);
  } catch (error) {
    await stop();
    throw error;
  }
  return { child, port, command, stop };
}

/**
 * Start the fake machine with a new key and identity. Its key is also in its folder's
 * `fleet-key` file (mode 0600), as a real machine's is. Returns `address`, `port`, `key`,
 * `machine`, `folder`, `keyFile()`, `pids()`, `stop()` (also `remove()`), and the steering
 * calls `mode`, `hello`, `report`, `rows`, `refuse`, `identity`, `runs`, `run`,
 * `requests`, `clear` (see `server/tests/fleet_fake_process.py`).
 */
export async function startFakeMachine() {
  const folder = newFolder("fake");
  const key = randomBytes(32).toString("hex");
  const machine = randomBytes(16).toString("hex");
  writeFileSync(join(folder, "fleet-key"), `${key}\n`, { mode: 0o600 });
  chmodSync(join(folder, "fleet-key"), 0o600);
  const { child, port, command, stop } = await startSteered("fleet_fake_process.py", {
    cwd: folder,
    first: { key, machine, folder },
    label: "The fake machine",
    portLabel: "fake machine port",
    cleanup: () => {
      rmSync(folder, { recursive: true, force: true });
      folders.delete(folder);
    },
  });
  return {
    address: `http://127.0.0.1:${port}`,
    port,
    key,
    machine,
    folder,
    keyFile: () => readFileSync(join(folder, "fleet-key"), "utf8"),
    pids: () => (groupAlive(child.pid) ? processTree(child.pid) : []),
    stop,
    remove: stop,
    mode: mode => command({ op: "mode", mode }),
    hello: patch => command({ op: "hello", patch }),
    report: patch => command({ op: "report", patch }),
    rows: rows => command({ op: "rows", rows }),
    refuse: (method, path, status, error) => command({ op: "refuse", method, path, status, error }),
    identity: id => command({ op: "machine", machine: id }),
    runs: () => command({ op: "runs" }),
    run: (id, patch) => command({ op: "run", id, patch }),
    requests: () => command({ op: "requests" }),
    clear: () => command({ op: "clear" }),
  };
}

/**
 * Start the server tests' scripted stand-in for Ollama (`server/tests/ollama_fake_process.py`)
 * listing `models`. No reply it gives is a real model's: the chats are answered by
 * `server/tests/evaluation_script.py`. Returns `address` (for `MODELLAB_OLLAMA_URL`), `port`,
 * `pids()`, `stop()` (also `remove()`), and the steering calls `delay(seconds)` (each chat
 * waits this long from now on), `chats()` (`{model, seed, judge}` for each chat answered)
 * and `requests()` (the paths it was asked, in order).
 */
export async function startFakeOllama({ models = ["qwen3:0.6b", "qwen3:1.7b"] } = {}) {
  const { child, port, command, stop } = await startSteered("ollama_fake_process.py", {
    cwd: join(server, "tests"),
    first: { models },
    label: "The stand-in for Ollama",
    portLabel: "stand-in for Ollama port",
  });
  return {
    address: `http://127.0.0.1:${port}`,
    port,
    pids: () => (groupAlive(child.pid) ? processTree(child.pid) : []),
    stop,
    remove: stop,
    delay: seconds => command({ op: "delay", seconds }),
    chats: () => command({ op: "chats" }),
    requests: () => command({ op: "requests" }),
  };
}

/**
 * On the suite's lab at `base`, remove every machine added at `address` and forget the
 * copies of runs sent to it, through the lab's deletion previews. For a spec's `finally`,
 * so a failed spec does not leave a machine that the specs after it would find.
 */
export async function forgetMachinesAt(base, address) {
  const forget = async (kind, id) => {
    const preview = await fetch(`${base}/api/deletions/${kind}/${id}`);
    if (!preview.ok) return;
    const { token } = await preview.json();
    await fetch(`${base}/api/deletions/${kind}/${id}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token }) });
  };
  const machines = (await (await fetch(`${base}/api/fleet/machines`)).json()).filter(item => item.address === address);
  const copies = await (await fetch(`${base}/api/fleet/runs`)).json();
  for (const { machine } of machines) {
    for (const copy of copies.filter(item => item.machine === machine)) await forget("fleet-remote-run", `${machine}-${copy.run_id}`);
    await forget("fleet-machine", machine);
  }
}
