import assert from "node:assert/strict";
import test from "node:test";

import { measureHybrid, ownIndexIdentity, searchWithSpelling } from "./hybrid-eval.mjs";

const own = new Set(["note:a", "note:b", "note:c"]);
const result = (entityId, sources = ["semantic"]) => ({ kind: "note", entityId, sources });
const response = (results, didYouMean = null) => ({
  mode: "hybrid", results, didYouMean, warnings: [], referenceToCome: false, tookMs: 2,
});
const foundByWords = results => results.some(row => row.sources.some(source => source !== "semantic"));

test("both arms preserve the original, take their own offered spelling and keep route order", async () => {
  const run = async spelling => {
    const paths = [];
    const inject = async ({ url }) => {
      const params = new URL(url, "http://fixture").searchParams;
      const q = params.get("q");
      paths.push(q);
      assert.equal(params.get("mode"), "hybrid");
      assert.equal(params.get("reference"), "later");
      assert.equal(params.get("limit"), "20");
      return { statusCode: 200, json: () => q === "mispelt" ? response([result("a")], { query: spelling })
        : response([result("c", ["keyword"]), result("b")]) };
    };
    const row = await searchWithSpelling(inject, "mispelt", own, foundByWords);
    assert.deepEqual(paths, ["mispelt", spelling]);
    return row;
  };
  const first = await run("one");
  const second = await run("two");
  assert.equal(first.original.query, "mispelt");
  assert.equal(first.scored.query, "one");
  assert.equal(second.scored.query, "two");
  assert.deepEqual(first.scored.body.results.map(row => row.entityId), ["c", "b"]);
});

test("a foreign result, false mode or live reference ends the comparison", async () => {
  for (const body of [response([result("other")]), { ...response([]), mode: "keyword" },
    { ...response([]), referenceToCome: true }]) {
    await assert.rejects(searchWithSpelling(async () => ({ statusCode: 200, json: () => body }), "q", own, foundByWords),
      /hybrid|fixture/i);
  }
});

test("entity and current hash identity must be complete, with valid unit vectors", () => {
  const good = Buffer.alloc(384 * 4);
  good.writeFloatLE(1, 4);
  const rows = [
    { kind: "note", entityId: "a", ordinal: 0, chunkHash: "one", vectorHash: "one", vector: good },
    { kind: "note", entityId: "b", ordinal: 0, chunkHash: "two", vectorHash: "two", vector: good },
  ];
  const all = new Set(["note:a", "note:b"]);
  assert.deepEqual(ownIndexIdentity(rows, all).chunks, 2);
  assert.throws(() => ownIndexIdentity([rows[0]], all), /incomplete/i);
  assert.throws(() => ownIndexIdentity([rows[0], { ...rows[1], vectorHash: "old" }], all), /incomplete/i);
  assert.throws(() => ownIndexIdentity([{ ...rows[0], vector: Buffer.alloc(1536) }, rows[1]], all), /vector/i);
});

test("known gains, useful hits, explicit no-answer and per-arm pattern coverage keep distinct counts", () => {
  const query = (id, grades, extras = {}) => ({ id, version: "fixture-v1", record: { q: id, pi: [], grades, ...extras } });
  const rows = [
    query("a", { a: 3 }, { pi: ["hit"] }),
    query("b", { a: 1 }, { pi: ["hit"] }),
    query("c", {}, { expect: "Nothing in the fixture library answers it: the search should say so." }),
    query("d", {}, { nonsense: true }),
  ];
  const traces = [[], [result("a")], [result("b")], []].map(results => ({ scored: { body: response(results) } }));
  const ndcg = (grades, ideal) => ideal.length ? (grades[0] ?? 0) / Math.max(...ideal) : null;
  const table = measureHybrid(rows, traces, (q, result) => q.grades[result.entityId] ?? 0,
    (_q, hit) => hit.entityId === "a" ? 3 : 0, ndcg, own.size);
  assert.equal(table.fixed.ndcg_at_5.denominator, 2);
  assert.equal(table.fixed.success_at_3.denominator, 1);
  assert.deepEqual(table.fixed.no_answer_false_positive, { numerator: 1, denominator: 1, rate: 1 });
  assert.deepEqual(table.fixed.recall_at_5, { numerator: 0, denominator: 0, rate: null });
  assert.deepEqual(table.pattern.ndcg_at_5, { numerator: 1, denominator: 1, rate: 1 });
  assert.equal(table.pattern.eligible_patterns, 2);
  assert.equal(table.fixed.nonsense_by_meaning.denominator, 1);
});
