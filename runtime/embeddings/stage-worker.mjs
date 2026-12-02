/** Stage the already installed, exact worker and shipping graph without changing the source checkout. */
import { cp, lstat, mkdir, readFile, realpath, stat } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { checkedWorkerModel, checkedWorkerRuntime } from "./worker-verify.mjs";

const pins = JSON.parse(await readFile(new URL("./worker-pins.json", import.meta.url)));
const LIMIT_PACKAGE_BYTES = 160 * 1024 * 1024;

async function readPackage(root, name) {
  for (let current = root; dirname(current) !== current; current = dirname(current)) {
    const modules = current.endsWith("/node_modules") ? current : join(current, "node_modules");
    try {
      const folder = await realpath(join(modules, name));
      const file = join(folder, "package.json");
      if ((await stat(file)).size > 32 * 1024) throw new Error("Unsupported package metadata size.");
      return { folder, info: JSON.parse(await readFile(file, "utf8")) };
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }
  throw new Error(`The pinned installed package ${name} is unavailable.`);
}

async function stage(args) {
  if (args.length !== 2) throw new Error("Pass the local Outpost checkout and a new private worker directory.");
  const source = await realpath(resolve(args[0]));
  const requested = resolve(args[1]);
  const output = join(await realpath(dirname(requested)), basename(requested));
  if (output === source || output.startsWith(source + "/")) throw new Error("Choose a fresh output outside the source checkout.");
  const app = join(source, "apps", "server");
  const semantic = join(app, "src", "modules", "semantic");
  const model = join(app, "models", "all-MiniLM-L6-v2");
  const known = new Map();
  async function gather(name, origin) {
    const { folder, info } = await readPackage(origin, name);
    const pin = pins.packages[name];
    if (!pin || info.name !== name || info.version !== pin.version || !folder.startsWith(source + "/")) {
      throw new Error("The locally installed worker dependency does not match the pinned closure.");
    }
    if (known.has(name)) {
      if (known.get(name) !== folder) throw new Error("More than one physical worker dependency was selected.");
      return;
    }
    known.set(name, folder);
    for (const dependency of Object.keys(info.dependencies ?? {})) await gather(dependency, folder);
  }
  for (const entry of ["@huggingface/tokenizers", "onnxruntime-web"]) await gather(entry, app);
  if (known.size !== Object.keys(pins.packages).length) throw new Error("Incomplete pinned package closure.");
  await mkdir(output, { mode: 0o700 });
  const worker = join(output, "worker"), reference = join(output, "reference");
  await mkdir(worker, { mode: 0o700 });
  await mkdir(join(reference, "onnx"), { mode: 0o700, recursive: true });
  const copy = (from, to) => cp(from, to, { errorOnExist: true, force: false });
  for (const file of Object.keys(pins.source)) await copy(join(semantic, file), join(worker, file));
  await copy(join(source, "LICENSE"), join(worker, "SOURCE-LICENSE.txt"));
  for (const spec of Object.values(pins.reference.files)) await copy(join(model, spec.path), join(reference, spec.path));
  await copy(join(model, "NOTICE.txt"), join(reference, "NOTICE.txt"));
  for (const [name, folder] of known) {
    const destination = join(output, "node_modules", name);
    if (pins.packages[name].bytes > LIMIT_PACKAGE_BYTES) throw new Error("The installed package exceeds the stage limit.");
    await mkdir(dirname(destination), { recursive: true, mode: 0o700 });
    let bytes = 0;
    let files = 0;
    const filter = async member => {
      const item = await lstat(member);
      if (item.isDirectory()) return true;
      bytes += item.size;
      files += 1;
      if (!item.isFile() || bytes > pins.packages[name].bytes || files > 2048) {
        throw new Error("The staged dependency exceeds the pinned file limit.");
      }
      return true;
    };
    await cp(folder, destination, { recursive: true, dereference: false, errorOnExist: true, force: false, filter });
  }
  await checkedWorkerRuntime(output);
  await checkedWorkerModel(reference);
  return output;
}

try { process.stdout.write(await stage(process.argv.slice(2)) + "\n"); }
catch (error) { console.error(error.message); process.exitCode = 1; }
