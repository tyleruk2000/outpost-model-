/** Open an exact staged encoder with the unchanged offline Outpost worker. */
import { createHash } from "node:crypto";
import { constants, readFileSync } from "node:fs";
import { lstat, open, readdir, realpath } from "node:fs/promises";
import { connect } from "node:net";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";

const pins = JSON.parse(readFileSync(new URL("./worker-pins.json", import.meta.url)));
const WIDTH = 384;
const MAX_MEMBER = 192 * 1024 * 1024;
const MAX_INPUT_UNITS = 60_000;
const MAX_CASES = 64;
const SHA = /^[0-9a-f]{64}$/;
const CASE_NAME = /^[a-z0-9][a-z0-9_-]{0,95}$/;
const MAX_LOAD_MS = 60_000;
const MAX_QUERY_MS = 30_000;
const NORM_TOLERANCE = 1e-5;

function requireCondition(ok, message) {
  if (!ok) throw new Error(message);
}

export function sha256(bytes) { return createHash("sha256").update(bytes).digest("hex"); }

function memberPath(root, relative) {
  requireCondition(typeof relative === "string" && /^[A-Za-z0-9_./@+~-]+$/.test(relative)
    && !isAbsolute(relative) && relative.split("/").every(part => part && part !== "." && part !== ".."), "Invalid staged member path.");
  return join(root, relative);
}

async function fileProof(root, relative, bytes) {
  const member = memberPath(root, relative);
  const status = await lstat(member);
  requireCondition(status.isFile() && status.nlink === 1 && await realpath(member) === member
    && status.size > 0 && status.size <= MAX_MEMBER && (bytes === undefined || status.size === bytes), "The staged member is missing or has an unexpected type or length.");
  const file = await open(member, constants.O_RDONLY | constants.O_NOFOLLOW);
  try {
    const before = await file.stat({ bigint: true });
    requireCondition(before.isFile() && before.nlink === 1n && before.size === BigInt(status.size), "The staged member changed.");
    const hash = createHash("sha256");
    const block = Buffer.alloc(1024 * 1024);
    let read = 0;
    while (read < status.size) {
      const length = Math.min(block.length, status.size - read);
      const result = await file.read(block, 0, length, read);
      requireCondition(result.bytesRead > 0, "A staged member was only partly read.");
      hash.update(block.subarray(0, result.bytesRead));
      read += result.bytesRead;
    }
    const after = await file.stat({ bigint: true });
    const named = await lstat(member, { bigint: true });
    requireCondition([after, named].every(point => ["dev", "ino", "size", "mtimeNs", "ctimeNs"].every(key => point[key] === before[key])),
      "A staged member changed while being checked.");
    return { sha256: hash.digest("hex"), size: read };
  } finally {
    await file.close();
  }
}

/** Check relative placement, exact length and bytes before using a staged member. */
export async function verifiedMember(root, relative, spec) {
  requireCondition(spec && Number.isSafeInteger(spec.bytes) && typeof spec.sha256 === "string" && SHA.test(spec.sha256), "Invalid staged member receipt.");
  const physical = await realpath(root);
  const proof = await fileProof(physical, relative, spec.bytes);
  requireCondition(proof.sha256 === spec.sha256, "The staged member checksum does not match.");
  return memberPath(physical, relative);
}

function wordRepeat(word, count) {
  requireCondition(typeof word === "string" && /^[a-z]{1,20}$/.test(word) && Number.isInteger(count) && count >= 1 && count <= 1024,
    "Invalid repeated-word control.");
  return Array(count).fill(word).join(" ");
}

/** Expand the frozen development controls without storing many copies of long text. */
export function controlCases(fixture) {
  requireCondition(fixture?.version === 1 && Array.isArray(fixture.cases) && fixture.cases.length <= MAX_CASES, "Invalid development controls.");
  return fixture.cases.map(row => {
    let text;
    switch (row.kind) {
      case "literal": text = row.text; break;
      case "repeat-word": text = wordRepeat(row.word, row.count); break;
      case "segments": {
        requireCondition(Array.isArray(row.segments) && row.segments.length <= 8, "Invalid multi-stretch control.");
        text = row.segments.map(part => wordRepeat(part.word, part.count)).join(" ");
        break;
      }
      case "utf16-boundary": {
        requireCondition(typeof row.prefix === "string" && row.prefix.length <= 32 && typeof row.tail === "string" && row.tail.length <= 32
          && row.filler === " " && Number.isInteger(row.units) && row.units >= 49_999 && row.units <= 50_001,
        "Invalid UTF-16 limit control.");
        text = row.prefix + row.filler.repeat(row.units - row.prefix.length - row.tail.length) + row.tail;
        break;
      }
      default: throw new Error("Unknown development control.");
    }
    return { id: row.id, text };
  });
}

function checkedCases(rows) {
  requireCondition(Array.isArray(rows) && rows.length > 0 && rows.length <= MAX_CASES, "Invalid worker case count.");
  const ids = new Set();
  for (const row of rows) {
    requireCondition(typeof row.id === "string" && CASE_NAME.test(row.id) && !ids.has(row.id)
      && typeof row.text === "string" && row.text.length <= MAX_INPUT_UNITS, "Invalid or duplicate worker case.");
    ids.add(row.id);
  }
  return rows;
}

/** Validate order and values returned by the actual worker without reconstructing them. */
export function checkVectorReply(reply, expectedId) {
  requireCondition(reply?.kind === "vectors" && reply.id === expectedId && reply.dimensions === WIDTH
    && reply.data instanceof Float32Array && reply.data.length === WIDTH, "The worker did not return the expected Float32 vector.");
  let square = 0;
  for (const value of reply.data) {
    requireCondition(Number.isFinite(value), "The worker returned a non-finite vector.");
    square += value * value;
  }
  requireCondition(Math.abs(Math.sqrt(square) - 1) <= NORM_TOLERANCE, "The worker returned a vector outside the frozen norm tolerance.");
  return reply.data;
}

/** Require local socket refusal from the host policy. A closed port alone is insufficient. */
export function requireOffline() {
  return new Promise((accepted, refused) => {
    const socket = connect({ host: "127.0.0.1", port: 9 });
    socket.setTimeout(1000);
    socket.once("connect", () => { socket.destroy(); refused(new Error("The worker process can open network sockets.")); });
    socket.once("timeout", () => { socket.destroy(); refused(new Error("The offline policy could not be verified.")); });
    socket.once("error", error => {
      if (error.code === "EPERM" || error.code === "EACCES") accepted();
      else refused(new Error("The offline policy could not be verified."));
    });
  });
}

async function directoryFiles(root, relative = "") {
  const path = relative ? memberPath(root, relative) : root;
  const names = [];
  for (const item of await readdir(path, { withFileTypes: true })) {
    const next = relative ? `${relative}/${item.name}` : item.name;
    if (item.isDirectory()) names.push(...await directoryFiles(root, next));
    else if (item.isFile()) names.push(next);
    else throw new Error("Unexpected link or special file in staged packages.");
  }
  return names;
}

async function verifyPackages(root) {
  for (const [name, pin] of Object.entries(pins.packages)) {
    const pkg = memberPath(root, "node_modules/" + name);
    requireCondition(await realpath(pkg) === pkg, "A staged package points outside its owned root.");
    const paths = (await directoryFiles(pkg)).sort();
    const members = {};
    let bytes = 0;
    for (const path of paths) {
      const item = await fileProof(pkg, path);
      members[path] = item;
      bytes += item.size;
    }
    requireCondition(bytes === pin.bytes && sha256(JSON.stringify(members)) === pin.sha256, "A staged package checksum does not match.");
  }
}

/** Open the checked runtime and the two WASM files as local data. */
export async function checkedWorkerRuntime(staged) {
  const root = await realpath(staged);
  const info = await lstat(root);
  requireCondition(info.isDirectory() && info.uid === process.getuid() && (info.mode & 0o077) === 0, "The staged worker root must be private.");
  requireCondition(process.versions.node === pins.node.version && process.arch === pins.node.arch && process.platform === pins.node.platform,
    "This worker verification needs the pinned Node runtime.");
  const interpreter = await realpath(process.execPath);
  await verifiedMember(dirname(interpreter), interpreter.split("/").at(-1),
    { bytes: (await lstat(interpreter)).size, sha256: pins.node.sha256 });
  for (const [name, spec] of Object.entries(pins.source)) await verifiedMember(root, "worker/" + name, spec);
  await verifyPackages(root);
  const wasmPath = "node_modules/onnxruntime-web/dist/";
  const loaderName = "ort-wasm-simd-threaded.mjs";
  const binaryName = "ort-wasm-simd-threaded.wasm";
  return { root, sourceRevision: pins.outpost_source_revision, worker: memberPath(root, "worker/embed.worker.ts"),
    runtime: {
      loader: await verifiedMember(root, wasmPath + loaderName, pins.wasm[loaderName]),
      binary: await verifiedMember(root, wasmPath + binaryName, pins.wasm[binaryName]),
    },
  };
}

/** Accept exactly the worker's local file contract for the selected graph. */
export async function checkedWorkerModel(modelRoot, model = pins.reference) {
  const root = await realpath(modelRoot);
  const members = model?.files;
  requireCondition(model?.dimensions === WIDTH && model.maxTokens === 256 && members
    && Object.keys(members).sort().join(",") === "model,tokenizer,tokenizerConfig", "Invalid worker model contract.");
  for (const spec of Object.values(members)) await verifiedMember(root, spec.path, spec);
  return { model, modelDir: root };
}

function awaitWorker(worker, next, timeout, action = () => {}, signal) {
  return new Promise((done, failed) => {
    let timer;
    const deadline = performance.now() + timeout;
    function finish(error, value) {
      clearTimeout(timer);
      worker.off("message", receive);
      worker.off("error", crashed);
      worker.off("exit", exited);
      signal?.removeEventListener("abort", aborted);
      if (error) failed(error);
      else done(value);
    }
    const crashed = () => finish(new Error("The unchanged worker crashed."));
    const exited = () => finish(new Error("The unchanged worker exited before replying."));
    const expired = () => finish(new Error("The unchanged worker reached its time limit."));
    const aborted = () => finish(signal.reason);
    function receive(reply) {
      if (performance.now() >= deadline) return expired();
      if (reply?.kind === "alive") return;
      try { finish(null, next(reply)); }
      catch (error) { finish(error); }
    }
    worker.on("message", receive);
    worker.once("error", crashed);
    worker.once("exit", exited);
    timer = setTimeout(expired, timeout);
    signal?.addEventListener("abort", aborted, { once: true });
    try {
      signal?.throwIfAborted();
      action();
    }
    catch (error) { finish(error); }
  });
}

/** Open a verified local graph in the unchanged worker for bounded sequential requests. */
export async function openUnchangedWorker(assets, selected, signal) {
  const began = performance.now();
  const worker = new Worker(pathToFileURL(assets.worker), {
    env: {}, execArgv: [], workerData: { ...selected, runtime: assets.runtime, threads: 1 },
    resourceLimits: { maxOldGenerationSizeMb: 192, maxYoungGenerationSizeMb: 24 },
  });
  worker.on("error", () => {});
  let currentId = 0;
  try {
    const ready = await awaitWorker(worker, reply => {
      requireCondition(reply?.kind === "ready" && reply.dimensions === WIDTH && Number.isFinite(reply.loadMs)
        && reply.loadMs >= 0, "The unchanged worker failed to open this model.");
      return reply;
    }, MAX_LOAD_MS, undefined, signal);
    return {
      ready, coldElapsedMs: performance.now() - began,
      async embed(text, urgent, signal) {
        requireCondition(typeof text === "string" && text.length <= MAX_INPUT_UNITS, "The worker input is too large.");
        const id = ++currentId;
        return awaitWorker(worker, reply => checkVectorReply(reply, id), MAX_QUERY_MS,
          () => worker.postMessage({ kind: "embed", id, texts: [text], urgent }), signal);
      },
      close: () => worker.terminate(),
    };
  } catch (error) {
    await worker.terminate();
    throw error;
  }
}

/** Measure ordered final vectors using the checked and unchanged worker. */
export async function runUnchangedWorker({ staged, modelRoot, model, cases }) {
  await requireOffline();
  const inputs = checkedCases(cases);
  const assets = await checkedWorkerRuntime(staged);
  const selected = await checkedWorkerModel(modelRoot, model);
  const worker = await openUnchangedWorker(assets, selected);
  try {
    const vectors = [];
    for (const item of inputs) {
      const started = performance.now();
      const data = await worker.embed(item.text, true);
      vectors.push({ id: item.id, input_sha256: sha256(Buffer.from(item.text, "utf16le")),
        vector_sha256: sha256(Buffer.from(data.buffer, data.byteOffset, data.byteLength)),
        values: [...data], wall_ms: performance.now() - started });
    }
    await checkedWorkerModel(modelRoot, model);
    return { version: 1, source: "unchanged-outpost-worker", source_revision: assets.sourceRevision,
      dimensions: WIDTH, threads: 1, model_sha256: selected.model.files.model.sha256, model_files: selected.model.files,
      load_ms: worker.ready.loadMs, cold_wall_ms: worker.coldElapsedMs, process_max_rss_kib: process.resourceUsage().maxRSS,
      node: pins.node, wasm: pins.wasm, vectors };
  } finally {
    await worker.close();
  }
}

async function main(args) {
  requireCondition(args.length === 3, "Pass the staged worker root, the shipped model folder and the frozen controls file.");
  const [staged, modelRoot, controls] = args.map(item => resolve(item));
  const stat = await lstat(controls);
  requireCondition(stat.isFile() && stat.size <= 32 * 1024, "The frozen controls are unavailable.");
  const raw = readFileSync(controls);
  const fixture = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw));
  const report = await runUnchangedWorker({ staged, modelRoot, cases: controlCases(fixture) });
  process.stdout.write(JSON.stringify({ ...report, controls_sha256: sha256(raw) }) + "\n");
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try { await main(process.argv.slice(2)); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
