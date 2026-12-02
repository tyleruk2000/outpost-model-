/** Separately labelled measurement of the operations behind one worker vector. */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { checkedWorkerModel, checkedWorkerRuntime, requireOffline, sha256 } from "./worker-verify.mjs";

const WIDTH = 384;
const CONTENT = 254;
const UTF16_LIMIT = 50_000;
const TRACE_COORDINATE = 7;

/** Give every contiguous block its own opening and closing marker. */
export function splitIds(ids) {
  if (ids.length < 2 || ids[0] !== 101 || ids.at(-1) !== 102) throw new Error("Unexpected marker IDs.");
  const count = ids.length - 2;
  const result = [];
  for (let start = 0; start < Math.max(1, count); start += CONTENT) {
    const end = Math.min(start + CONTENT, count);
    result.push({ weight: end - start, ids: [ids[0], ...ids.slice(start + 1, end + 1), ids.at(-1)] });
  }
  return result;
}

function setUnit(vector) {
  let squares = 0;
  for (const value of vector) squares += value * value;
  const norm = Math.sqrt(squares);
  if (!Number.isFinite(norm) || norm <= 0) throw new Error("A diagnostic vector cannot be normalised.");
  for (let coordinate = 0; coordinate < vector.length; coordinate++) vector[coordinate] /= norm;
  return norm;
}

/** Return the Float32 weighted sum, its unit vector and the divisor. */
export function weightedUnit(vectors, weights) {
  if (vectors.length < 2 || vectors.length !== weights.length) throw new Error("Incomplete stretch vectors.");
  const accumulated = new Float32Array(vectors[0].length);
  for (let index = 0; index < vectors.length; index++) {
    if (vectors[index].length !== accumulated.length || !Number.isInteger(weights[index]) || weights[index] <= 0) {
      throw new Error("Incomplete stretch coordinates or content weights.");
    }
    for (let coordinate = 0; coordinate < accumulated.length; coordinate++) {
      accumulated[coordinate] += vectors[index][coordinate] * weights[index];
    }
  }
  const final = new Float32Array(accumulated);
  return [accumulated, final, setUnit(final)];
}

/** Compare all coordinates, with cosine and maximum coordinate drift shown separately. */
export function coordinateComparison(a, b) {
  if (a.length !== b.length || a.length === 0) throw new Error("Vector widths differ.");
  let dot = 0, xx = 0, yy = 0, largest = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) throw new Error("A compared coordinate is non-finite.");
    dot += a[i] * b[i];
    xx += a[i] * a[i];
    yy += b[i] * b[i];
    largest = Math.max(largest, Math.abs(a[i] - b[i]));
  }
  if (xx === 0 || yy === 0) throw new Error("A compared vector has zero length.");
  const cosine = Math.max(-1, Math.min(1, dot / Math.sqrt(xx * yy)));
  return { cosine, cosine_distance: 1 - cosine, max_abs: largest };
}

function meanStates(hidden, count) {
  const mean = new Float32Array(WIDTH);
  for (let token = 0; token < count; token++) {
    for (let coordinate = 0; coordinate < WIDTH; coordinate++) {
      const value = hidden[token * WIDTH + coordinate];
      if (!Number.isFinite(value)) throw new Error("Non-finite hidden coordinate.");
      mean[coordinate] += value;
    }
  }
  for (let coordinate = 0; coordinate < WIDTH; coordinate++) mean[coordinate] /= count;
  return mean;
}

async function loadBytes(selected, spec) {
  const bytes = await readFile(join(selected.modelDir, spec.path));
  if (bytes.length !== spec.bytes || sha256(bytes) !== spec.sha256) throw new Error("The diagnostic asset changed.");
  return bytes;
}

async function measure(ort, session, item, tokenizer, keepStates) {
  const retained = item.text.slice(0, UTF16_LIMIT);
  const { ids, tokens } = tokenizer.encode(retained);
  const pieces = splitIds(ids);
  const stretches = [];
  const vectors = [];
  for (const piece of pieces) {
    const length = piece.ids.length;
    const shape = [1, length];
    const mask = Array(length).fill(1);
    const feeds = {
      input_ids: new ort.Tensor("int64", BigInt64Array.from(piece.ids.map(BigInt)), shape),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(length).fill(1n), shape),
    };
    if (session.inputNames.includes("token_type_ids")) feeds.token_type_ids = new ort.Tensor("int64", new BigInt64Array(length), shape);
    let output;
    try {
      output = (await session.run(feeds)).last_hidden_state;
      if (!output || output.dims.join(",") !== shape.concat(WIDTH).join(",") || !(output.data instanceof Float32Array)) {
        throw new Error("Unexpected diagnostic token-state shape.");
      }
      const hidden = output.data;
      const mean = meanStates(hidden, length);
      const meanCoordinate = mean[TRACE_COORDINATE];
      const norm = setUnit(mean);
      vectors.push(mean);
      stretches.push({ ids: piece.ids, mask, weight: piece.weight, shape: [1, length, WIDTH], norm,
        mean_coordinate: meanCoordinate, unit_coordinate: mean[TRACE_COORDINATE],
        ...(keepStates ? { unit_vector: [...mean], coordinate_rows: Array.from({ length }, (_, row) => hidden[row * WIDTH + TRACE_COORDINATE]),
          hidden_f32: Buffer.from(hidden.buffer, hidden.byteOffset, hidden.byteLength).toString("base64") } : {}),
      });
    } finally {
      output?.dispose();
      Object.values(feeds).forEach(tensor => tensor.dispose());
    }
  }
  const [sum, final, norm] = vectors.length === 1 ? [null, vectors[0], null] : weightedUnit(vectors, pieces.map(part => part.weight));
  return { id: item.id, input_sha256: sha256(Buffer.from(item.text, "utf16le")), retained_utf16_units: retained.length,
    omitted_utf16_units: item.text.length - retained.length, ids, tokens, coordinate: TRACE_COORDINATE, stretches,
    weighted_coordinate: sum?.[TRACE_COORDINATE] ?? null, combined_norm: norm, final: [...final] };
}

/** Run the same local graph and policies separately from the unchanged worker. */
export async function runDiagnostic({ staged, modelRoot, model, cases, detailedIds = [] }) {
  await requireOffline();
  const assets = await checkedWorkerRuntime(staged);
  const selected = await checkedWorkerModel(modelRoot, model);
  const tokeniserEntry = "node_modules/@huggingface/tokenizers/dist/tokenizers.mjs";
  const ortEntry = "node_modules/onnxruntime-web/dist/ort.node.min.mjs";
  const { Tokenizer } = await import(pathToFileURL(join(assets.root, tokeniserEntry)).href);
  const ort = await import(pathToFileURL(join(assets.root, ortEntry)).href);
  const files = selected.model.files;
  const decode = async spec => JSON.parse((await loadBytes(selected, spec)).toString("utf8"));
  const tokenizer = new Tokenizer(await decode(files.tokenizer), await decode(files.tokenizerConfig));
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { mjs: pathToFileURL(assets.runtime.loader).href, wasm: pathToFileURL(assets.runtime.binary).href };
  ort.env.wasm.wasmBinary = await readFile(assets.runtime.binary);
  ort.env.logLevel = "error";
  if (!Array.isArray(cases) || cases.length < 1 || cases.length > 64 || cases.some(item => typeof item.text !== "string" || item.text.length > 60_000)) {
    throw new Error("The diagnostic inputs exceed their measured bounds.");
  }
  const session = await ort.InferenceSession.create(await loadBytes(selected, files.model), { executionProviders: ["wasm"] });
  try {
    const measured = [];
    for (const item of cases) measured.push(await measure(ort, session, item, tokenizer, detailedIds.includes(item.id)));
    return { version: 1, source: "separate-lab-diagnostic", dimensions: WIDTH, threads: 1,
      source_revision: assets.sourceRevision, model_files: files, measured };
  } finally {
    await session.release();
  }
}
