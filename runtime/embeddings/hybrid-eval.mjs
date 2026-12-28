/** Compare real frozen Outpost own-entity search policies through the pinned route. */
import { lstat, mkdir, readFile, realpath, stat } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { pathToFileURL } from "node:url";
import { candidateContract, workerModel } from "./worker-compare.mjs";
import { checkedWorkerModel, checkedWorkerRuntime, openUnchangedWorker, requireOffline, sha256 } from "./worker-verify.mjs";

const EXPLICIT_NO_ANSWER = "Nothing in the fixture library answers it: the search should say so.";
const WIDTH = 384;
const INJECT_HEADERS = { host: "localhost", "x-outpost-request": "1" };

function insist(ok, message) {
  if (!ok) throw new Error(message);
}

function key(item) {
  return `${item.kind}:${item.entityId}`;
}

function metric(values) {
  const eligible = values.filter(value => value !== null);
  const numerator = eligible.reduce((total, value) => total + Number(value), 0);
  return { numerator, denominator: eligible.length, rate: eligible.length ? numerator / eligible.length : null };
}

/** Inject the original search, then optionally take the pinned CLI's spelling offer. */
export async function searchWithSpelling(inject, query, own, foundByWords) {
  async function request(q) {
    const params = new URLSearchParams({ q, mode: "hybrid", limit: "20", offset: "0", reference: "later" });
    const start = performance.now();
    const reply = await inject({ method: "GET", url: "/api/search?" + params, headers: INJECT_HEADERS });
    const elapsedMs = performance.now() - start;
    const body = reply.json();
    insist(reply.statusCode === 200 && body.mode === "hybrid" && body.referenceToCome === false
      && Array.isArray(body.results) && Array.isArray(body.warnings) && !body.warnings.some(row => row.source === "semantic"),
      "The pinned hybrid route did not use the required policy.");
    insist(body.results.every(row => own.has(key(row)) && Array.isArray(row.sources) && row.sources.length),
      "Hybrid search returned a result outside the fixture.");
    return { query: q, elapsed_ms: elapsedMs, body };
  }
  const original = await request(query);
  const spelling = original.body.didYouMean?.query;
  const followed = typeof spelling === "string" && spelling.length > 0 && !foundByWords(original.body.results);
  const scored = followed ? await request(spelling) : original;
  return { original, followed, scored, elapsed_ms: original.elapsed_ms + (followed ? scored.elapsed_ms : 0) };
}

/** Check every expected own entity and current chunk/vector content binding. */
export function ownIndexIdentity(rows, own) {
  const entityKeys = new Set();
  const chunkKeys = new Set();
  const identity = [];
  for (const row of rows) {
    const entityKey = key(row);
    const chunkKey = `${entityKey}:${row.ordinal}`;
    insist(own.has(entityKey) && !chunkKeys.has(chunkKey) && row.chunkHash && row.vectorHash === row.chunkHash,
      "The hybrid fixture index is incomplete, duplicated or from another inventory.");
    const bytes = row.vector;
    insist(Buffer.isBuffer(bytes) && bytes.length === WIDTH * 4, "Invalid vector in the hybrid fixture index.");
    let squared = 0;
    for (let offset = 0; offset < bytes.length; offset += 4) {
      squared += bytes.readFloatLE(offset) ** 2;
    }
    insist(Number.isFinite(squared) && Math.abs(Math.sqrt(squared) - 1) <= 1e-5,
      "Invalid unit vector in the hybrid fixture index.");
    entityKeys.add(entityKey);
    chunkKeys.add(chunkKey);
    identity.push([row.kind, row.entityId, row.ordinal, row.chunkHash]);
  }
  insist(entityKeys.size === own.size && rows.length > 0, "The hybrid fixture index is incomplete.");
  return { entities: own.size, chunks: rows.length, identity_sha256: sha256(JSON.stringify(identity)) };
}

function uniqueResults(results) {
  const seen = new Set();
  return results.filter(row => {
    const id = key(row);
    if (seen.has(id)) return false;
    seen.add(id);
    return true;
  });
}

/** Score fixed entity judgements and the CLI's independent returned-pool metric. */
export function measureHybrid(queries, traces, gradeById, gradeByPattern, ndcg, inventorySize) {
  insist(queries.length === traces.length, "Missing search observations.");
  const rows = queries.map((query, index) => {
    const { record } = query;
    const results = traces[index].scored.body.results;
    const known = results.map(result => gradeById(record, result));
    const ideal = Object.values(record.grades);
    const answers = ideal.filter(grade => grade >= 2).length;
    const complete = ideal.length === inventorySize;
    const patterns = record.pi.length > 0;
    const patternGrades = patterns ? uniqueResults(results).map(result => gradeByPattern(record, result)) : null;
    const explicit = record.expect === EXPLICIT_NO_ANSWER;
    return {
      id: query.id, version: query.version, query: record.q, judged_entities: ideal.length, complete,
      fixed: {
        ndcg_at_5: ndcg(known, ideal), success_at_3: answers ? known.slice(0, 3).some(grade => grade >= 2) : null,
        recall_at_5: complete && answers ? known.slice(0, 5).filter(grade => grade >= 2).length / answers : null,
        zero_result: ideal.some(grade => grade > 0) ? results.length === 0 : null,
        no_answer_false_positive: explicit ? results.length > 0 : null,
        nonsense_by_meaning: record.nonsense === true ? results.some(row => row.sources.every(source => source === "semantic")) : null,
      },
      pattern_eligible: patterns,
      pattern_ndcg_at_5: patterns ? ndcg(patternGrades, patternGrades.filter(grade => grade > 0)) : null,
      ranking: results.map((result, position) => ({
        rank: position + 1, kind: result.kind, id: result.entityId, grade: record.grades[result.entityId] ?? null,
      })),
    };
  });
  const names = ["ndcg_at_5", "success_at_3", "recall_at_5", "zero_result", "no_answer_false_positive", "nonsense_by_meaning"];
  return {
    rows, fixed: Object.fromEntries(names.map(name => [name, metric(rows.map(row => row.fixed[name]))])),
    coverage: { queries: queries.length, candidate_pairs: queries.length * inventorySize,
      judged_pairs: rows.reduce((count, row) => count + row.judged_entities, 0),
      complete_queries: rows.filter(row => row.complete).length },
    pattern: { eligible_patterns: rows.filter(row => row.pattern_eligible).length,
      ndcg_at_5: metric(rows.map(row => row.pattern_ndcg_at_5)) },
  };
}

const SOURCE_RECEIPT = new URL("../../examples/embeddings/fixtures/development-sources.json", import.meta.url);
const SOURCE_SHA = "491722a2d32d66a705c12edffd07ccf956046ae69a230dece2777080605610ae";
const OUTPOST_STAGE_SHA = "29c31c1e5d81d415b427cd1ef20bcf1708dc473feaab4dc9f3e0b614ac9d0eb9";
const PASSED_Q8_REPORT = "07756bdb727bab47df72e176f7234ab0232cecc87c1d6e6382dc4894743399b0";

/** Read one bounded JSON input whose SHA-256 must be `expected`; `changed` says which input
 * differed and what to do, as the person running the comparison needs it. */
async function pinnedJson(path, expected, changed, maximum = 2 * 1024 * 1024) {
  const status = await lstat(path);
  insist(status.isFile() && status.size > 0 && status.size <= maximum, "A bounded development input is unavailable.");
  const raw = await readFile(path);
  insist(raw.length === status.size && (!expected || sha256(raw) === expected), changed);
  return JSON.parse(raw);
}

const STAGE_CHANGED = "The staged Outpost app's stage-receipt.json is not the receipt this version pins. Stage the app again with examples/embeddings/stage_development.py outpost-app.";
const INPUT_CHANGED = name => `${name} in the inputs folder is not the frozen file this comparison pins. `
  + "Stage the inputs again with examples/embeddings/stage_development.py inputs.";

function child(root, name) {
  const pieces = name.split("/");
  insist(!isAbsolute(name) && pieces.every(piece => piece && piece !== ".." && piece !== "."), "Invalid staged member path.");
  return join(root, name);
}

async function verifiedStage(stage, pin) {
  const root = await realpath(stage);
  const status = await stat(root);
  insist(status.uid === process.getuid() && !(status.mode & 0o077), "The Outpost test stage must be private.");
  const receipt = await pinnedJson(join(root, "stage-receipt.json"), OUTPOST_STAGE_SHA, STAGE_CHANGED, 8 * 1024 * 1024);
  insist(receipt.revision === pin.outpost_pin, "The Outpost stage is for another source revision.");
  const { readlink } = await import("node:fs/promises");
  for (const [name, kind, size, digest] of receipt.entries) {
    const path = child(root, name);
    const info = await lstat(path);
    if (kind === "symlink") {
      insist(info.isSymbolicLink() && await readlink(path) === size
        && (await realpath(path)).startsWith(root + "/"), "A staged Outpost dependency escapes its root.");
    } else {
      insist(info.isFile() && info.size === size && sha256(await readFile(path)) === digest,
        "A pinned Outpost source or dependency changed.");
    }
  }
  return root;
}

/** Pair exact passing candidate bytes with the earlier compatibility report. */
export async function passingCandidate(config) {
  const candidate = await candidateContract(config.candidate);
  const report = await pinnedJson(config.compatibility, PASSED_Q8_REPORT,
    "The compatibility report named in comparison.json is not the passing worker comparison this comparison pins.",
    8 * 1024 * 1024);
  insist(report.passed === true && report.candidate_id === candidate.id
    && report.parent.lineage_sha256 === candidate.parent.lineage_sha256
    && candidate.graphs.fp32.sha256 === "96e15980d5e19e010be09e230a5bbc39a1a2d9a8760465018f9c5fb58029285f"
    && candidate.graphs.q8.sha256 === "9852504c6f289256aeacccca7f26bb5f18a90fb05fdadbfd2ce305bf3db4d4bf",
  "The selected export is not the frozen passing comparison candidate.");
  return candidate;
}

async function openLocalProvider(config, root, arm) {
  const { BUILT_IN_MODEL, BUILT_IN_MODEL_ID } = await import(pathToFileURL(join(root,
    "apps/server/src/modules/semantic/built-in-model.ts")));
  const candidate = arm === "tuned" ? await passingCandidate(config) : null;
  const contract = candidate ? workerModel(candidate, "q8") : BUILT_IN_MODEL;
  const modelDir = candidate ? config.candidate : config.shipping;
  const modelId = candidate ? "modellab:" + candidate.id : BUILT_IN_MODEL_ID;
  const assets = await checkedWorkerRuntime(config.worker);
  const selected = await checkedWorkerModel(modelDir, contract);
  let current;
  let busy = false;
  let workerFailure;
  let encoded = 0;
  const provider = {
    modelId, provider: candidate ? "modellab" : modelId.split(":")[0], model: modelId.split(":")[1],
    async check() { return { ok: true, dimensions: WIDTH }; },
    async embed(texts, kind, signal) {
      if (workerFailure) throw workerFailure;
      insist(!busy && texts.length <= 256, "Unexpected concurrent or oversized hybrid provider request.");
      busy = true;
      try {
        signal?.throwIfAborted();
        current ??= await openUnchangedWorker(assets, selected, signal);
        const vectors = [];
        for (const text of texts) vectors.push(await current.embed(text, kind === "query", signal));
        encoded += vectors.length;
        return vectors;
      } catch (error) {
        workerFailure = error;
        await current?.close();
        current = undefined;
        throw error;
      } finally {
        busy = false;
      }
    },
  };
  return {
    provider, info: () => ({ model_id: modelId, graph_sha256: selected.model.files.model.sha256,
      artifact_bytes: Object.values(selected.model.files).reduce((bytes, row) => bytes + row.bytes, 0),
      worker_revision: assets.sourceRevision, threads: 1, encoded, worker_load_ms: current?.ready.loadMs ?? null,
      worker_cold_wall_ms: current?.coldElapsedMs ?? null }),
    close: async () => {
      await current?.close();
      await checkedWorkerModel(modelDir, contract);
    },
  };
}

async function indexProof(ctx, own, modelId) {
  const semantic = await ctx.services.semantic.status();
  const jobs = ctx.jobs.list({ types: ["semantic.index"] });
  insist(semantic.ready && semantic.modelId === modelId && semantic.dimensions === WIDTH && semantic.build?.state === "succeeded"
    && jobs.length > 0 && jobs.every(job => job.state === "succeeded") && semantic.otherModels.length === 0
    && semantic.embeddedChunks === semantic.totalChunks, "The hybrid fixture index did not finish for the exact model.");
  const entities = ctx.sqlite.prepare("SELECT kind, entity_id AS entityId FROM search_entities").all();
  insist(entities.length === own.size && entities.every(row => own.has(key(row))), "Unexpected indexed own entities.");
  const rows = ctx.sqlite.prepare(`
    SELECT e.kind, e.entity_id AS entityId, c.ordinal, c.content_hash AS chunkHash,
           m.content_hash AS vectorHash, m.vector
      FROM chunks c JOIN search_entities e ON c.entity_row_id = e.id
      LEFT JOIN embeddings m ON m.chunk_id = c.id AND m.model_id = ?
     WHERE c.text <> '' ORDER BY e.kind, e.entity_id, c.ordinal
  `).all(modelId);
  insist(rows.length === semantic.totalChunks, "The hybrid fixture index has an incomplete chunk inventory.");
  return ownIndexIdentity(rows, own);
}

async function bytesIfPresent(file) {
  try { return (await stat(file)).size; }
  catch (error) { if (error.code === "ENOENT") return 0; throw error; }
}

async function hybridRun(action, config, arm) {
  await requireOffline();
  const pin = await pinnedJson(SOURCE_RECEIPT, SOURCE_SHA,
    "examples/embeddings/fixtures/development-sources.json is not the version hybrid-eval.mjs pins.");
  const root = await verifiedStage(config.outpost, pin);
  const entitySpec = pin.hybrid;
  const entities = await pinnedJson(join(config.inputs, "hybrid-own-entities.json"), entitySpec.frozen_entities_sha256,
    INPUT_CHANGED("hybrid-own-entities.json"));
  const queries = await pinnedJson(join(config.inputs, "hybrid-ordinary-queries.json"), entitySpec.frozen_rows_sha256,
    INPUT_CHANGED("hybrid-ordinary-queries.json"));
  const { library } = await import(pathToFileURL(join(root, "scripts/search-eval/library.mjs")));
  const helpers = await import(pathToFileURL(join(root, "scripts/search-eval/metrics.mjs")));
  const frozenEntities = new Map(entities.map(row => [key(row), row]));
  const actualEntities = library();
  insist(actualEntities.length === entitySpec.entity_count && frozenEntities.size === entitySpec.entity_count
    && actualEntities.every((row, index) => key(row) === key(entities[index]))
    && queries.length === entitySpec.eligible_query_records, "The pinned own-entity fixture changed.");
  const own = new Set(frozenEntities.keys());

  const output = await realpath(config.output);
  const outputInfo = await stat(output);
  insist(outputInfo.isDirectory() && outputInfo.uid === process.getuid() && !(outputInfo.mode & 0o077),
    "The experiment requires its own private output root.");
  const folder = join(output, arm);
  if (action === "build") await mkdir(folder, { mode: 0o700 });
  insist(await realpath(folder) === folder, "The fixture path must belong to the experiment.");
  const data = join(folder, "data");
  const { buildApp } = await import(pathToFileURL(join(root, "apps/server/src/app.ts")));
  const { loadConfig } = await import(pathToFileURL(join(root, "apps/server/src/config.ts")));
  const { besideWordsFor, LOOSE_BELOW } = await import(pathToFileURL(join(root, "apps/server/src/modules/search/service.ts")));
  const local = await openLocalProvider(config, root, arm);
  const { provider } = local;
  const { app, ctx } = await buildApp(loadConfig({
    NODE_ENV: "test", OUTPOST_DATA_DIR: data, OUTPOST_STORAGE_ROOTS: join(folder, "library"),
    OUTPOST_WEB_DIR: join(folder, "no-web"), OUTPOST_CATALOG_DIR: join(folder, "no-catalog"),
    OUTPOST_PORTABLE: "true", OUTPOST_ALLOWED_HOSTS: "localhost", OUTPOST_HOST: "127.0.0.1",
  }));
  let report;
  try {
    ctx.services.semantic.overrideProvider(provider);
    await app.ready();
    insist(!app.server.listening && ctx.services.semantic.provider() === provider, "The disposable hybrid provider is unavailable.");
    const policies = besideWordsFor(provider.modelId);
    const settings = ctx.services.settings;
    if (action === "build") {
      const started = performance.now();
      for (const entity of actualEntities) ctx.services.search.upsert(entity);
      const upsertMs = performance.now() - started;
      const configured = await app.inject({ method: "PATCH", url: "/api/settings", headers: INJECT_HEADERS, payload: {
        "search.semantic.enabled": true, "search.includeReference": false,
      } });
      insist(configured.statusCode === 200, `The local fixture could not configure hybrid search (HTTP ${configured.statusCode}).`);
      await ctx.services.semantic.settled();
      await ctx.jobs.whenIdle(240_000);
      const index = await indexProof(ctx, own, provider.modelId);
      ctx.sqlite.pragma("wal_checkpoint(TRUNCATE)");
      report = { index, ingest_ms: upsertMs, build_ms: performance.now() - started - upsertMs,
        successful_vectors: local.info().encoded, failed_vectors: 0 };
    } else {
      insist(settings.get("search.includeReference") === false && settings.get("search.semantic.enabled") === true,
        "The stored fixture search configuration changed.");
      const index = await indexProof(ctx, own, provider.modelId);
      const first = await searchWithSpelling(app.inject.bind(app), queries[0].record.q, own, helpers.foundByWords);
      const traces = [];
      for (const { record } of queries) {
        traces.push(await searchWithSpelling(app.inject.bind(app), record.q, own, helpers.foundByWords));
      }
      const metrics = measureHybrid(queries, traces, helpers.gradeById, helpers.gradeByPattern, helpers.ndcg, own.size);
      report = { index, cold_original_ms: first.original.elapsed_ms, cold: first, traces, metrics };
    }
    report.provider = local.info();
    report.policy = { mode: "hybrid", unanchored_floor: policies.unanchored, semantic_floor: policies.floor,
      meaning_only_limit: policies.most, loose_floor: LOOSE_BELOW,
      keyword_weight: settings.get("search.hybrid.keywordWeight"),
      semantic_weight: settings.get("search.hybrid.semanticWeight"),
      index_batch_size: settings.get("search.semantic.batchSize"), reference: "later", include_reference: false,
      limit: 20, offset: 0, exact: false, loose: false, kinds: null, tag: null,
      grouping: "Outpost route groups passages by entity, then collapses identical titles" };
    report.storage = { database_bytes: await bytesIfPresent(join(data, "outpost.db")),
      wal_bytes: await bytesIfPresent(join(data, "outpost.db-wal")) };
    report.process_max_rss_kib = process.resourceUsage().maxRSS;
  } finally {
    await app.close();
    await local.close();
  }
  return report;
}

async function main([action, file, arm]) {
  insist(["build", "measure"].includes(action) && ["shipping", "tuned"].includes(arm) && file,
    "Use build or measure with a frozen configuration and a model arm.");
  const config = await pinnedJson(resolve(file), null, "");
  process.stdout.write(JSON.stringify(await hybridRun(action, config, arm)));
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  await main(process.argv.slice(2));
}
