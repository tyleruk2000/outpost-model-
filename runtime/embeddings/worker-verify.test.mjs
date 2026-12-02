import assert from "node:assert/strict";
import { mkdtemp, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readFileSync } from "node:fs";
import test from "node:test";
import { checkVectorReply, controlCases, verifiedMember } from "./worker-verify.mjs";

const fixture = JSON.parse(readFileSync(new URL("../../examples/embeddings/minilm/tests/fixtures/export-controls.json", import.meta.url)));

test("frozen controls reconstruct exact content and UTF-16 boundaries", () => {
  const rows = new Map(controlCases(fixture).map(row => [row.id, row.text]));
  assert.equal(rows.size, 14);
  assert.equal(rows.get("empty"), "");
  assert.equal(rows.get("pieces-255").split(" ").length, 255);
  assert.equal(rows.get("different-stretches").split(" ").slice(254).join(" "), "radio ".repeat(6) + "radio");
  assert.equal(rows.get("utf16-49999").length, 49_999);
  assert.equal(rows.get("utf16-50000").length, 50_000);
  assert.equal(rows.get("utf16-50001").slice(0, 50_000).charCodeAt(49_999), 0xd840);
  assert.throws(() => controlCases({ ...fixture, cases: [{ id: "excess", kind: "repeat-word", word: "pump", count: 10_000_000 }] }));
});

test("worker vectors require one expected Float32 row with the correct identity", () => {
  const values = new Float32Array(384);
  values[2] = 1;
  const reply = { kind: "vectors", id: 7, dimensions: 384, data: values };
  assert.deepEqual(checkVectorReply(reply, 7), values);
  for (const changed of [
    { ...reply, id: 6 }, { ...reply, dimensions: 383 }, { ...reply, data: new Float64Array(values) },
    { ...reply, data: new Float32Array(384) }, { ...reply, data: Float32Array.from([NaN, ...values.subarray(1)]) },
  ]) assert.throws(() => checkVectorReply(changed, 7));
});

test("checked member rejects changed, out-of-root, symlinked and partial files", async () => {
  const root = await mkdtemp(join(tmpdir(), "minilm-worker-member-"));
  try {
    const expected = { bytes: 3, sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" };
    await writeFile(join(root, "member"), "abc");
    assert.equal(await verifiedMember(root, "member", expected), await realpath(join(root, "member")));
    await assert.rejects(verifiedMember(root, "missing", expected));
    await assert.rejects(verifiedMember(root, "../member", expected));
    await symlink("member", join(root, "alias"));
    await assert.rejects(verifiedMember(root, "alias", expected));
    await writeFile(join(root, "member"), "ab");
    await assert.rejects(verifiedMember(root, "member", expected));
    await writeFile(join(root, "member"), "xyz");
    await assert.rejects(verifiedMember(root, "member", expected));
  } finally {
    await rm(root, { recursive: true });
  }
});
