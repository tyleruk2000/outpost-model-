import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext, type Locator, type TestInfo } from "@playwright/test";
import type { DatasetInfo, TokeniserInfo } from "../web/src/api/types";
import type { Comparison } from "../web/src/features/tokenisers/compare/compareApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const TEXT = " abab \té🙂\n� ";

async function makeDataset(request: APIRequestContext, name: string, text: string) {
  const made = await request.post("/api/datasets", { data: {
    name, private: true, sources: [{ type: "text", title: name, text }],
  } });
  expect(made.ok(), await made.text()).toBeTruthy();
  const dataset: DatasetInfo = await made.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  return dataset.id;
}

async function makeTokeniser(request: APIRequestContext, datasetId: string, type: "char" | "bpe", bpeSize = 273) {
  const made = await request.post("/api/tokenisers", { data: {
    dataset_id: datasetId,
    type,
    ...(type === "bpe" ? { vocab_size: bpeSize } : {}),
  } });
  expect(made.ok(), await made.text()).toBeTruthy();
  const info: TokeniserInfo = await made.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${info.id}`)).json()).status).toBe("ready");
  return info.id;
}

type Native = { revision: string; ids: number[]; decoded: string; unknown: number[]; partial: [number, string][] };

function nativeEncodings(ids: string[], text: string): Native[] {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const script = [
    "import hashlib, json, sys",
    "from pathlib import Path",
    "from modellab.tokenisers.store import tokeniser_from_bytes",
    "from modellab.tokenisers.bpe import BPETokeniser",
    "root, text, *selected = sys.argv[1:]",
    "def partial(tok, ids):",
    "    if not isinstance(tok, BPETokeniser): return []",
    "    found = []",
    "    for index, id_ in enumerate(ids):",
    "        raw = tok._token_bytes(id_)",
    "        try: raw.decode('utf-8')",
    "        except UnicodeDecodeError: found.append([index, raw.hex(' ')])",
    "    return found",
    "results = []",
    "for id_ in selected:",
    "    raw = (Path(root) / 'tokenisers' / id_ / 'tokeniser.json').read_bytes()",
    "    tok = tokeniser_from_bytes(raw)",
    "    ids = tok.encode(text)",
    "    results.append(dict(revision=hashlib.sha256(raw).hexdigest(), ids=ids, decoded=tok.decode(ids),",
    "                        unknown=[i for i, id_ in enumerate(ids) if id_ == tok.unknown_id], partial=partial(tok, ids)))",
    "print(json.dumps(results))",
  ].join("\n");
  return JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", script, data, text, ...ids], {
    encoding: "utf8",
  })) as Native[];
}

async function capture(target: Locator, info: TestInfo, label: string) {
  await target.evaluate(element => {
    const focus = document.activeElement;
    if (focus instanceof HTMLElement && element.contains(focus)) focus.blur();
    element.scrollIntoView({ block: "start" });
  });
  const clip = await target.evaluate(element => {
    const box = element.getBoundingClientRect();
    const y = Math.max(0, Math.ceil(box.top));
    return {
      x: Math.ceil(box.left), y, width: Math.floor(box.width), height: Math.floor(Math.min(innerHeight, box.bottom) - y),
    };
  });
  const path = info.outputPath(`${label}.png`);
  await target.page().screenshot({ clip, path });
  await info.attach(label, { path, contentType: "image/png" });
}

async function selectNextPiece(arm: Locator, index: number) {
  const options = arm.getByRole("listbox").getByRole("option");
  const previous = options.nth(index - 1);
  const target = options.nth(index);
  await previous.press("Enter");
  await expect(previous).toHaveAttribute("aria-selected", "true");
  await previous.press("ArrowRight");
  await expect(target).toBeFocused();
  await arm.page().keyboard.press("Enter");
  await expect(target).toHaveAttribute("aria-selected", "true");
}

test("compares exact Unicode and byte pieces from two fitted catalogue files", async ({ context, page, request, baseURL }, info) => {
  const local = new URL(baseURL!).origin;
  const problems: string[] = [];
  const observed: { path: string; body: unknown }[] = [];
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === local) return route.fallback();
    problems.push(`Outside the lab: ${url.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", error => { if (["error", "warning"].includes(error.type())) problems.push(error.text()); });
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (!path.startsWith("/api/")) return;
    if (outgoing.method() === "POST" || /^\/api\/datasets\/[^/]+\//.test(path)) {
      observed.push({ path, body: outgoing.postDataJSON() });
    }
  });

  const corpus = Array.from({ length: 48 }, (_, index) =>
    `Harbour note ${index}. abab abab abab. Green reeds lean towards the tide. é �.`).join("\n");
  const dataset = await makeDataset(request, "Authored private harbour lexicon", corpus);
  const a = await makeTokeniser(request, dataset, "char");
  const b = await makeTokeniser(request, dataset, "bpe");
  const [charExpected, bpeExpected] = nativeEncodings([a, b], TEXT);
  expect(charExpected!.unknown.length).toBeGreaterThan(0);
  expect(bpeExpected!.partial).toContainEqual(expect.arrayContaining(["f0"]));

  await page.goto("/tokenisers");
  await page.getByRole("link", { name: "Compare saved tokenisers" }).press("Enter");
  await expect(page).toHaveTitle("Compare saved tokenisers · Model lab");
  await page.getByRole("combobox", { name: "Tokeniser A" }).selectOption(a);
  await page.getByRole("combobox", { name: "Tokeniser B" }).selectOption(b);
  const field = page.getByRole("textbox", { name: "Text to compare" });
  await field.fill(TEXT);
  expect(observed).toEqual([]);
  const response = page.waitForResponse(outgoing => new URL(outgoing.url()).pathname === "/api/tokenisers/compare");
  await page.getByRole("button", { name: "Compare", exact: true }).press("Enter");
  const saved = await response;
  expect(saved.ok(), await saved.text()).toBeTruthy();
  expect(saved.headers()["cache-control"]).toBe("no-store");
  const result: Comparison = await saved.json();
  expect(observed).toEqual([{ path: "/api/tokenisers/compare", body: { text: TEXT, a: { id: a }, b: { id: b } } }]);
  expect(result.input).toEqual({
    code_points: Array.from(TEXT).length, utf8_bytes: Buffer.byteLength(TEXT),
    sha256: createHash("sha256").update(TEXT, "utf8").digest("hex"),
  });

  const armA = page.getByRole("region", { name: "A · Character" });
  const armB = page.getByRole("region", { name: "B · Byte-pair" });
  for (const [arm, values, expected] of [[armA, result.a, charExpected!], [armB, result.b, bpeExpected!]] as const) {
    expect(values.revision).toBe(expected.revision);
    expect(values.pieces.map(piece => piece.id)).toEqual(expected.ids);
    expect(values.unknown_positions).toEqual(expected.unknown);
    expect(values.decoded).toBe(expected.decoded);
    expect(values.pieces.flatMap((piece, index) => piece.kind === "partial_utf8" ? [[index, piece.bytes_hex]] : []))
      .toEqual(expected.partial);
    await expect(arm.getByRole("listbox").getByRole("option")).toHaveCount(expected.ids.length);
    await arm.getByText("Exact decoded text", { exact: true }).press("Enter");
    await expect(arm.locator("details[open] code")).toHaveText(JSON.stringify(expected.decoded));
    await arm.getByText("Exact decoded text", { exact: true }).press("Enter");
    await expect(arm.getByRole("link", { name: "Open current catalogue entry" })).toHaveAttribute("href", `/tokenisers/${values.id}`);
  }

  const emojiIndex = Array.from(TEXT).indexOf("🙂");
  await selectNextPiece(armA, emojiIndex);
  await expect(armA.getByText("f0 9f 99 82", { exact: true })).toBeVisible();
  await expect(armA.getByText(/contains an unseen code point/)).toBeVisible();

  const fragmentIndex = bpeExpected!.partial.find(([, hex]) => hex === "f0")![0];
  await selectNextPiece(armB, fragmentIndex);
  await expect(armB.getByText("f0", { exact: true })).toBeVisible();
  await expect(armB.getByText(/can also contain complete code points/)).toBeVisible();

  const results = page.locator(".tokeniser-compare__results");
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      if (width === 390) {
        await selectNextPiece(armA, emojiIndex);
        await capture(armA, info, `compare-saved-tokenisers-390-${theme.toLowerCase()}`);
        await expect(armA.getByText("f0 9f 99 82", { exact: true })).toBeInViewport();
        await selectNextPiece(armB, fragmentIndex);
        await capture(armB, info, `compare-saved-tokenisers-390-b-${theme.toLowerCase()}`);
        await expect(armB.getByText("f0", { exact: true })).toBeInViewport();
        await expect(armB.getByText("Text preview", { exact: true })).toBeInViewport();
      } else {
        await capture(results, info, `compare-saved-tokenisers-${width}-${theme.toLowerCase()}`);
      }
    }
  }

  const tooLong = "🙂".repeat(121);
  await field.fill(tooLong);
  await expect(field).toHaveValue(tooLong);
  await expect(armA).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Compare", exact: true })).toBeDisabled();
  expect(observed).toHaveLength(1);
  await field.fill("");
  await page.getByRole("button", { name: "Compare", exact: true }).press("Enter");
  await expect(page.getByText("Empty input has no per-token ratio.")).toBeVisible();
  await expect(page.getByText("Bytes per token", { exact: true })).toHaveCount(0);
  expect(observed[1]).toEqual({ path: "/api/tokenisers/compare", body: {
    text: "", a: { id: a, expected_revision: charExpected!.revision }, b: { id: b, expected_revision: bpeExpected!.revision },
  } });
  expect(observed).toHaveLength(2);
  expect(new URL(page.url()).search).toBe("");
  expect(problems).toEqual([]);

  const proof = info.outputPath("saved-tokeniser-pair-proof.json");
  writeFileSync(proof, JSON.stringify({ submitted: TEXT, charExpected, bpeExpected, result, observed }, null, 2) + "\n");
  await info.attach("saved-tokeniser-pair-proof", { path: proof, contentType: "application/json" });
});

test("inspects a mixed UTF-8 byte piece and re-encodes the cropped text with the same fitted rules", async ({ page, request }, info) => {
  const dataset = await makeDataset(request, "Authored private accented lines", "aé\n".repeat(48));
  const a = await makeTokeniser(request, dataset, "char");
  const b = await makeTokeniser(request, dataset, "bpe", 257);
  const [nativeA, nativeB] = nativeEncodings([a, b], "aê");
  expect(nativeB!.ids).toEqual([256, 170]);
  expect(nativeB!.partial).toEqual([[0, "61 c3"], [1, "aa"]]);

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/tokenisers/compare?a=${a}`);
  await expect(page.getByRole("combobox", { name: "Tokeniser A" })).toHaveValue(a);
  await page.getByRole("combobox", { name: "Tokeniser B" }).selectOption(b);
  const input = page.getByRole("textbox", { name: "Text to compare" });
  const submit = page.getByRole("button", { name: "Compare", exact: true });
  async function compare(text: string): Promise<Comparison> {
    await input.fill(text);
    const finished = page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/tokenisers/compare");
    await submit.press("Enter");
    const reply = await finished;
    expect(reply.ok(), await reply.text()).toBeTruthy();
    return reply.json();
  }

  const full = await compare("aê");
  expect(full.a.pieces.map(piece => piece.id)).toEqual(nativeA!.ids);
  expect(full.b.pieces.map(piece => piece.id)).toEqual(nativeB!.ids);
  expect(full.b.pieces[0]).toEqual({
    id: 256, text: "a�", byte_start: 0, byte_end: 2, kind: "partial_utf8", bytes_hex: "61 c3",
  });
  expect(full.b.decoded).toBe("aê");
  const arm = page.getByRole("region", { name: "B · Byte-pair" });
  const mixed = arm.getByRole("listbox").getByRole("option").first();
  await mixed.press("Enter");
  await expect(mixed).toHaveAccessibleName(/a�\s*256.*starts or ends inside a Unicode code point.*decode completely/i);
  await expect(arm.getByText("Text preview", { exact: true })).toBeVisible();
  await expect(arm.getByText('"a�"', { exact: true })).toBeVisible();
  await expect(arm.getByText("61 c3", { exact: true })).toBeVisible();
  await expect(arm.getByText(/can also contain complete code points/)).toBeVisible();
  await capture(arm, info, "compare-saved-tokenisers-boundary-390");
  await expect(arm.getByText("61 c3", { exact: true })).toBeInViewport();

  const cropped = await compare("ê");
  expect(cropped.b.revision).toBe(full.b.revision);
  expect(cropped.b.pieces.map(piece => piece.id)).toEqual([195, 170]);
  expect(cropped.b.decoded).toBe("ê");
  const proof = info.outputPath("saved-tokeniser-boundary-proof.json");
  writeFileSync(proof, JSON.stringify({ nativeA, nativeB, full, cropped }, null, 2) + "\n");
  await info.attach("saved-tokeniser-boundary-proof", { path: proof, contentType: "application/json" });
});
