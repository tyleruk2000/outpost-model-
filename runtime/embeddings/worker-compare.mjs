/** Compare actual worker arms on frozen local development text and inventory. */
import { lstat, mkdir, readFile, writeFile } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { coordinateComparison, runDiagnostic } from "./worker-diagnostic.mjs";
import { controlCases, runUnchangedWorker, sha256 } from "./worker-verify.mjs";

const CONTROLS = new URL("../../examples/embeddings/minilm/tests/fixtures/export-controls.json", import.meta.url);
const FROZEN_CONTROLS_SHA = "21127d994f91374e19041e4f56c8bbb29af1adb6f4cfb8ffc66c821676676518";
const MAX_PROJECTION = 16 * 1024 * 1024;
const PRECISIONS = ["fp32", "q8"];
const HEX = /^[0-9a-f]{64}$/;

function insist(ok, message) { if (!ok) throw new Error(message); }

async function jsonBytes(path, limit, expected) {
  const node = await lstat(path);
  insist(node.isFile() && node.nlink === 1 && node.size > 0 && node.size <= limit, "Incomplete local JSON evidence.");
  const raw = await readFile(path);
  insist(raw.length === node.size && (!expected || sha256(raw) === expected), "The local JSON evidence changed.");
  return { raw, value: JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)) };
}

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
  }
  return value;
}

/** Reopen the immutable candidate identity before handing either graph to the worker. */
export async function candidateContract(root) {
  const { raw, value } = await jsonBytes(join(root, "candidate.json"), 64 * 1024);
  const { id, ...body } = value;
  insist(value.format === "modellab-minilm-onnx" && value.version === 1 && id === basename(root)
    && id === "minilm-onnx-" + sha256(JSON.stringify(canonical(body)))
    && raw.equals(Buffer.from(JSON.stringify(canonical(value)))), "The selected candidate identity changed.");
  insist(value.policy?.width === 384 && value.policy.positions === 256 && value.policy.utf16_limit === 50_000
    && value.policy.batch_size === 1 && value.quantisation?.format === "dynamic-q8", "Unexpected candidate worker policy.");
  return value;
}

/** Create only the model file contract consumed by the unchanged worker. */
export function workerModel(candidate, precision) {
  insist(PRECISIONS.includes(precision), "Unknown export precision.");
  const graph = candidate.graphs[precision];
  insist(graph.path === `model.${precision}.onnx` && graph.opset === 17 && graph.output_name === "last_hidden_state"
    && graph.output_dtype === "float32" && graph.input_dtype === "int64" && graph.output_shape.join(",") === "1,tokens,384"
    && (precision === "q8" ? graph.q8_matmul_count > 0 : graph.q8_matmul_count === 0), "The graph receipt has an unexpected contract.");
  const member = (path, spec) => {
    insist(spec && Number.isSafeInteger(spec.size) && spec.size > 0 && HEX.test(spec.sha256), "The candidate file receipt is incomplete.");
    return { path, bytes: spec.size, sha256: spec.sha256 };
  };
  return { name: candidate.id, dimensions: 384, maxTokens: 256, licence: "Apache-2.0",
    files: { model: member(graph.path, graph), tokenizer: member("tokenizer.json", candidate.files["tokenizer.json"]),
      tokenizerConfig: member("tokenizer_config.json", candidate.files["tokenizer_config.json"]) } };
}

async function readCases(selectionPath) {
  const { raw, value: fixture } = await jsonBytes(CONTROLS, 32 * 1024, FROZEN_CONTROLS_SHA);
  const demo = fixture.rank_demo;
  const { value: selection } = await jsonBytes(selectionPath, MAX_PROJECTION, demo.selection_sha256);
  insist(selection.bundle_id === demo.bundle_id, "The fixed pair bundle changed.");
  const question = selection.evaluation.queries.find(row => row.id === demo.question_id);
  insist(question && question.version === demo.question_version && question.split === demo.split
    && JSON.stringify(question.inventory_ids) === JSON.stringify(demo.candidate_ids)
    && JSON.stringify(canonical(question.grades)) === JSON.stringify(canonical(demo.grades)), "The frozen ranking changed.");
  const passages = new Map(selection.evaluation.passages.map(row => [row.id, row.text]));
  const cases = [...controlCases(fixture), { id: question.id, text: question.text },
    ...demo.candidate_ids.map(id => ({ id, text: passages.get(id) }))];
  return { fixture, controlsSha: sha256(raw), question, passages, cases };
}

/** Compare every measured passage at full width, with stable ties by saved ID. */
export function ranks(vectors, demo) {
  const byId = new Map(vectors.map(row => [row.id, row.values]));
  const question = byId.get(demo.question_id);
  insist(question && demo.candidate_ids.every(id => byId.has(id)), "One arm has an incomplete ranking inventory.");
  return demo.candidate_ids.map(id => ({ id, score: coordinateComparison(question, byId.get(id)).cosine,
    grade: demo.grades[id] ?? null })).sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1))
    .map((row, index, ordered) => ({ ...row, rank: index + 1,
      margin_to_next: index + 1 < ordered.length ? row.score - ordered[index + 1].score : null }));
}

/** Preserve actual rank-order reversals and top-k overlap on the same inventory. */
export function rankChanges(before, after, k) {
  const primary = new Map(before.map(row => [row.id, row.rank]));
  const selected = new Set(before.slice(0, k).map(row => row.id));
  insist(before.length === after.length && after.every(row => primary.has(row.id)), "Ranking inventories differ.");
  const reversals = [];
  for (const [index, better] of after.entries()) {
    for (const worse of after.slice(index + 1)) {
      if (primary.get(better.id) > primary.get(worse.id)) reversals.push({ above_after: better.id, above_before: worse.id });
    }
  }
  return { k, top_k_overlap: after.slice(0, k).filter(row => selected.has(row.id)).length,
    changed_ranks: after.filter(row => row.rank !== primary.get(row.id)).length, reversals };
}

async function save(output, name, value) {
  const raw = Buffer.from(JSON.stringify(value) + "\n");
  await writeFile(join(output, name), raw, { flag: "wx", mode: 0o600 });
  return { path: name, bytes: raw.length, sha256: sha256(raw) };
}

/** Collect checked candidate and shipping worker output and explicit diagnostic results. */
export async function compareWorkers({ staged, reference, candidateRoot, projection, output }) {
  const candidate = await candidateContract(candidateRoot);
  const { fixture, controlsSha, cases, question, passages } = await readCases(projection);
  const demo = fixture.rank_demo;
  const tolerance = fixture.tolerances;
  await mkdir(output, { mode: 0o700 });
  const workers = {}, ordinals = {}, detailed = {}, receipts = {};
  for (const arm of [...PRECISIONS, "shipped"]) {
    const modelRoot = arm === "shipped" ? reference : candidateRoot;
    const model = arm === "shipped" ? undefined : workerModel(candidate, arm);
    const unchanged = await runUnchangedWorker({ staged, modelRoot, model, cases });
    const detailedIds = arm === "fp32" ? fixture.cases.map(row => row.id) : ["one-piece", "different-stretches"];
    const diagnostic = await runDiagnostic({ staged, modelRoot, model, cases, detailedIds });
    for (const [index, report] of diagnostic.measured.entries()) {
      insist(report.id === unchanged.vectors[index]?.id && report.input_sha256 === unchanged.vectors[index].input_sha256,
        "The separate diagnostic used a different text or order.");
    }
    receipts[arm] = { unchanged: await save(output, `${arm}-worker.json`, unchanged),
      diagnostic: await save(output, `${arm}-diagnostic.json`, diagnostic) };
    workers[arm] = unchanged;
    ordinals[arm] = ranks(unchanged.vectors, demo);
    detailed[arm] = diagnostic.measured;
  }
  const diagnostics = [];
  for (const [arm, rows] of Object.entries(detailed)) {
    for (const [index, item] of rows.entries()) {
      const drift = coordinateComparison(workers[arm].vectors[index].values, item.final);
      diagnostics.push({ arm, id: item.id, ...drift,
        passed: drift.max_abs <= tolerance.diagnostic_coordinate_max_error && drift.cosine_distance <= tolerance.diagnostic_cosine_distance_max });
    }
  }
  const precision = workers.q8.vectors.map((row, index) => {
    const multi = detailed.q8[index].stretches.length > 1;
    const drift = coordinateComparison(workers.fp32.vectors[index].values, row.values);
    const floor = multi ? tolerance.q8_multi_cosine_min : tolerance.q8_short_cosine_min;
    return { id: row.id, stretches: detailed.q8[index].stretches.length, cosine_floor: floor, ...drift,
      passed: drift.cosine >= floor && drift.max_abs <= tolerance.q8_coordinate_max_error };
  });
  const summary = { version: 1, candidate_id: candidate.id, parent: candidate.parent, controls_sha256: controlsSha,
    tolerance, receipts, bytes: Object.fromEntries(Object.entries(workers).map(([arm, report]) => [arm, report.model_files.model.bytes])),
    timing: Object.fromEntries(Object.entries(workers).map(([arm, report]) => [arm, { load_ms: report.load_ms,
      cold_wall_ms: report.cold_wall_ms, warm_ms: report.vectors.map(row => row.wall_ms) }])),
    diagnostic: diagnostics, precision, passed: [...diagnostics, ...precision].every(row => row.passed),
    ranking: { id: demo.question_id, bundle_id: demo.bundle_id, question: question.text, rows: ordinals,
      passages: Object.fromEntries(demo.candidate_ids.map(id => [id, passages.get(id)])),
      float_to_q8: rankChanges(ordinals.fp32, ordinals.q8, demo.k), shipped_to_tuned_q8: rankChanges(ordinals.shipped, ordinals.q8, demo.k) } };
  await save(output, "worker-comparison.json", summary);
  return summary;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const args = process.argv.slice(2);
    insist(args.length === 5, "Pass the checked worker, shipping model, candidate, frozen selection and new output paths.");
    const [staged, reference, candidateRoot, projection, output] = args.map(item => resolve(item));
    const report = await compareWorkers({ staged, reference, candidateRoot, projection, output });
    process.stdout.write(JSON.stringify({ id: report.candidate_id, worker_tolerances_passed: report.passed }) + "\n");
    if (!report.passed) process.exitCode = 2;
  } catch (error) { console.error(error.message); process.exitCode = 1; }
}
