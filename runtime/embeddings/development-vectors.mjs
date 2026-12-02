/** Read real vectors from the exact unchanged Outpost worker on frozen development text. */
import { readFile, lstat } from "node:fs/promises";
import { passingCandidate } from "./hybrid-eval.mjs";
import { workerModel } from "./worker-compare.mjs";
import { runUnchangedWorker, sha256 } from "./worker-verify.mjs";

const [arm, configPath, inputPath] = process.argv.slice(2);
const precision = { "tuned-onnx-fp32": "fp32", "tuned-onnx-per-channel-q8": "q8" }[arm];
if (!precision && arm !== "shipping-q8") throw new Error("Unknown ONNX comparison arm.");
const size = (await lstat(inputPath)).size;
if (size > 256 * 1024) throw new Error("The development vector inputs are too large.");
const config = JSON.parse(await readFile(configPath));
const raw = await readFile(inputPath);
const cases = JSON.parse(raw);
if (cases.length !== 61) throw new Error("The development vector inventory changed.");
const candidate = precision ? await passingCandidate(config) : null;
const model = candidate ? workerModel(candidate, precision) : undefined;
const result = await runUnchangedWorker({
  staged: config.worker, modelRoot: candidate ? config.candidate : config.shipping, model, cases,
});
process.stdout.write(JSON.stringify({ arm, inputs_sha256: sha256(raw),
  artifact_bytes: Object.values(result.model_files).reduce((sum, row) => sum + row.bytes, 0), ...result }));
