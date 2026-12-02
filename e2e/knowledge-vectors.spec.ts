import { expect, test, type APIRequestContext, type APIResponse, type Locator } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

type Point = { x: number; y: number };
type ProjectedChunk = Point & { chunk_id: string };
type Candidate = {
  chunk_id: string;
  rank: number;
  score: number;
  dense: { encoding: { encoded_prefix: string; coordinates: number[] }; coordinate_products: number[] };
};
type Search = {
  id: string;
  digest: string;
  retrieval: { revision: string };
  selected_chunk_ids: string[];
  candidates: Candidate[];
  encoded_query: { encoded_prefix: string; coordinates: number[] };
  projection: {
    method: "pca";
    source_dimensions: 32;
    fit: "valid_passages";
    valid_passage_count: number;
    points: ProjectedChunk[];
    query: Point;
    unavailable_reason: null;
    explained_variance_ratio: [number, number];
  };
};
type Job = { id: string; state: string; result_id: string | null; error: unknown };

async function json<T>(pending: Promise<APIResponse>): Promise<T> {
  const response = await pending;
  expect(response.ok(), `${response.url()} returned ${response.status()}: ${response.ok() ? "" : await response.text()}`).toBe(true);
  return await response.json() as T;
}

async function finishJob(request: APIRequestContext, job: Job): Promise<string> {
  let status = job;
  await expect.poll(async () => {
    status = await json<Job>(request.get(`/api/knowledge/work/${job.id}`));
    return status;
  }).toMatchObject({ state: "complete", error: null });
  expect(status.result_id).toMatch(/^[a-f0-9]{32}$/);
  return status.result_id!;
}

async function realSearch(request: APIRequestContext): Promise<Search> {
  const { data_dir } = await json<{ data_dir: string }>(request.get("/api/system"));
  assertDisposableDataDir(data_dir);

  const corpus = await json<{ bundle_id: string }>(request.post("/api/embeddings/bundles/authored"));
  const run = await json<{ id: string }>(request.post("/api/runs", { data: { kind: "embedding", config: {
    pair_bundle_id: corpus.bundle_id, steps: 1, checkpoint_interval: 1, batch_queries: 3, seed: 91,
  } } }));
  await expect.poll(() => json(request.get(`/api/runs/${run.id}`)), { timeout: 40_000 })
    .toMatchObject({ kind: "embedding", status: "finished", checkpoints: [0, 1] });
  const encoder = await json<{ revision: string }>(request.post("/api/knowledge/models/pin", { data: {
    kind: "scratch_encoder", run_id: run.id, step: 1,
  } }));

  const notes = await json<{ id: string }>(request.post("/api/datasets", { data: {
    name: "Field station vector notes", private: false,
    sources: [
      { title: "Brine pump", text: "Prime the brine pump before opening the intake valve. Check the warning lamp before starting the motor." },
      { title: "Slip trays", text: "Slip trays jam when damp paper curls against the copper feed roller. Set wet log sheets on the drying rack." },
      { title: "Ridge watch", text: "Report wind shear at the ridge anemometer during the dawn watch. Log gust speeds in the purple notebook." },
      { title: "Fog beacon", text: "Use the short-wave radio when fog obscures the west beacon. The lookout checks the spare batteries at sunset." },
    ].map(source => ({ type: "text", ...source })),
  } }));
  await expect.poll(() => json(request.get(`/api/datasets/${notes.id}`))).toMatchObject({ status: "ready" });
  const prepare = { dataset_id: notes.id, recipe: { size: 96, overlap: 8 } };
  const preview = await json<{ digest: string }>(request.post("/api/knowledge/preview", { data: prepare }));
  const snapshot = await finishJob(request, await json<Job>(request.post("/api/knowledge/prepare", { data: {
    ...prepare, expected_digest: preview.digest,
  } })));
  const id = await finishJob(request, await json<Job>(request.post("/api/knowledge/search", { data: {
    snapshot_id: snapshot, question: "Which brine pump warning should I read before starting the motor?", top_k: 2,
    retrieval: { kind: "scratch_encoder", run_id: run.id, step: 1, expected_revision: encoder.revision },
  } })));
  const search = await json<Search>(request.get(`/api/knowledge/searches/${id}`));
  expect(search.retrieval.revision).toBe(encoder.revision);
  expect(search.projection).toMatchObject({ method: "pca", source_dimensions: 32, fit: "valid_passages", unavailable_reason: null });
  expect(search.projection.points.length).toBeGreaterThanOrEqual(3);
  expect(search.projection.points).toHaveLength(search.projection.valid_passage_count);
  expect(search.projection.query).toEqual({ x: expect.any(Number), y: expect.any(Number) });
  expect(search.encoded_query.coordinates).toHaveLength(32);
  expect(search.candidates.map(row => row.rank)).toEqual(search.candidates.map((_, i) => i + 1));
  expect(search.selected_chunk_ids).toEqual(search.candidates.slice(0, 2).map(row => row.chunk_id));
  return search;
}

async function svgPoint(marker: Locator, saved: Point) {
  await expect(marker).toHaveAttribute("data-projection-x", String(saved.x));
  await expect(marker).toHaveAttribute("data-projection-y", String(saved.y));
  const drawn = await marker.evaluate(node => {
    const matrix = (node as SVGGElement).transform.baseVal.getItem(0).matrix;
    return { x: matrix.e, y: matrix.f };
  });
  return { saved, drawn };
}

test("reopens real dense search coordinates and navigates the linked passage evidence", async ({ page, request, baseURL }, info) => {
  test.setTimeout(90_000);
  const search = await realSearch(request);
  const url = `/knowledge/searches/${search.id}`;
  const points = new Map(search.projection.points.map(point => [point.chunk_id, point]));
  const errors: string[] = [];
  const external: string[] = [];
  const mutations: string[] = [];
  const origin = new URL(baseURL!).origin;
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", sent => { if (sent.method() === "POST") mutations.push(new URL(sent.url()).pathname); });
  await page.route("**/*", route => {
    const target = new URL(route.request().url());
    if (target.origin === origin) return route.fallback();
    external.push(target.origin);
    return route.abort("blockedbyclient");
  });

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(url);
  const plot = page.getByRole("group", { name: "Passage vector map", exact: true });
  const pointButton = (rank: number) => plot.getByRole("button", { name: `Passage at rank ${rank} on the map`, exact: true });
  const ranked = page.getByRole("table", { name: "Ranked passage scores" });
  const inspectRank = (rank: number) => ranked.getByRole("button", { name: `Inspect rank ${rank}`, exact: true });
  await expect(plot).toBeVisible();
  await expect(plot.getByRole("button")).toHaveCount(search.projection.points.length);
  await expect(plot.locator("..")).toContainText("cosine similarity across all 32 coordinates");

  // Verify the rendered markers use one shared pixel scale and origin, including the question.
  const placed = await Promise.all(search.candidates.map(row => svgPoint(pointButton(row.rank), points.get(row.chunk_id)!)));
  placed.push(await svgPoint(plot.getByRole("img", { name: "Question on the map" }), search.projection.query));
  const ordered = [...placed].sort((a, b) => a.saved.x - b.saved.x);
  const left = ordered[0]!;
  const right = ordered.at(-1)!;
  const scale = (right.drawn.x - left.drawn.x) / (right.saved.x - left.saved.x);
  expect(scale).toBeGreaterThan(0);
  for (const { saved, drawn } of placed) {
    expect(drawn.x).toBeCloseTo(left.drawn.x + (saved.x - left.saved.x) * scale, 3);
    expect(drawn.y).toBeCloseTo(left.drawn.y - (saved.y - left.saved.y) * scale, 3);
  }

  // Follow two consecutive arrow movements without moving the focus manually.
  await pointButton(1).focus();
  await page.keyboard.press("ArrowRight");
  await expect(pointButton(2)).toBeFocused();
  await expect(pointButton(2)).toHaveAttribute("aria-pressed", "true");
  await expect(inspectRank(2)).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("ArrowRight");
  await expect(pointButton(3)).toBeFocused();
  await expect(inspectRank(3)).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("heading", { name: "Passage at rank 3", exact: true })).toBeVisible();

  await page.getByRole("button", { name: "Technical", exact: true }).press("Enter");
  const fallback = page.getByRole("table", { name: "Projected passage coordinates" });
  const mapped = (rank: number) => fallback.getByRole("button", { name: `Inspect mapped rank ${rank}`, exact: true });
  const queryCells = fallback.getByRole("row", { name: /^Question / }).getByRole("cell");
  await expect(queryCells.nth(0)).toHaveText(String(search.projection.query.x));
  await expect(queryCells.nth(1)).toHaveText(String(search.projection.query.y));
  await mapped(2).press("Enter");
  await expect(mapped(2)).toHaveAttribute("aria-pressed", "true");
  await expect(pointButton(2)).toHaveAttribute("aria-pressed", "true");
  await expect(inspectRank(2)).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("heading", { name: "Passage at rank 2", exact: true })).toBeVisible();

  const second = search.candidates[1]!;
  const stored = points.get(second.chunk_id)!;
  const row = mapped(2).locator("../..");
  await expect(row.getByRole("cell")).toHaveText([String(stored.x), String(stored.y), String(second.score), "Selected"]);
  await expect(inspectRank(2).locator("../..")).toContainText(String(second.score));
  const vectors = page.getByRole("table", { name: "Saved vector coordinates" });
  await expect(vectors.getByRole("row")).toHaveCount(33);
  await expect(vectors.getByRole("row").nth(1).getByRole("cell")).toHaveText([
    String(search.encoded_query.coordinates[0]), String(second.dense.encoding.coordinates[0]), String(second.dense.coordinate_products[0]),
  ]);
  await expect(page.getByRole("heading", { name: "Passage prefix", exact: true }).locator("..").locator("mark"))
    .toHaveText(second.dense.encoding.encoded_prefix);

  await page.emulateMedia({ reducedMotion: "reduce" });
  const themeButtons = page.getByRole("group", { name: "Theme" });
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
    for (const theme of ["Light", "Dark"]) {
      await themeButtons.getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      expect(await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      // Keep labels and exact coordinates readable; narrow screens scroll the table.
      for (const cell of [mapped(2), queryCells.nth(0), queryCells.nth(1)]) {
        expect(await cell.evaluate(element => {
          const range = document.createRange();
          range.selectNodeContents(element);
          // React can split one line into several text nodes.
          return new Set(Array.from(range.getClientRects(), rect => Math.round(rect.top))).size;
        })).toBe(1);
      }
      if (width === 390) {
        const scroll = page.getByRole("region", { name: "Projected passage coordinates", exact: true });
        await expect(scroll).toHaveAttribute("tabindex", "0");
        expect(await scroll.evaluate(element => element.scrollWidth > element.clientWidth)).toBe(true);
      }
      const label = `knowledge-vector-map-${width}-${theme.toLowerCase()}`;
      const path = info.outputPath(`${label}.png`);
      await plot.locator("..").screenshot({ path, animations: "disabled", style: "header { visibility: hidden !important; }" });
      await info.attach(label, { path, contentType: "image/png" });
    }
  }

  await page.reload();
  await expect(plot).toBeVisible();
  await svgPoint(plot.getByRole("img", { name: "Question on the map" }), search.projection.query);
  expect(await json<Search>(request.get(`/api/knowledge/searches/${search.id}`))).toEqual(search);
  expect(mutations).toEqual([]);
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});
