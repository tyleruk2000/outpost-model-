import { execFileSync } from "node:child_process";
import { expect, test, type Locator, type Page, type TestInfo } from "@playwright/test";
import type { DownloadDetailData, DownloadLists, DownloadPlan, DownloadSettings } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const fitText = "The rain fell on the wet orchard. The river passed the apple trees. abcdefghijklmnopqrstuvwxyz.\n".repeat(90);
const widths = [1440, 390];
const themes = ["Light", "Dark"];

async function display(page: Page, width: number, theme: string) {
  await page.setViewportSize({ width, height: 844 });
  await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
}

async function capture(page: Page, target: Locator, width: number, theme: string, name: string, info: TestInfo) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
  await target.screenshot({ path: info.outputPath(`${name}-${width}-${theme.toLowerCase()}.png`), animations: "disabled",
    style: ".shell__header { position: static !important; visibility: hidden !important; }" });
}

test("makes the real local Settings send a short test and opens ordinary Chat without sending again", async ({ page, request, baseURL }, info) => {
  test.setTimeout(60_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const datasetReply = await request.post("/api/datasets", { data: { name: "Authored orchard note", private: false,
    sources: [{ type: "text", title: "Orchard", text: fitText }] } });
  expect(datasetReply.ok(), await datasetReply.text()).toBeTruthy();
  const dataset = await datasetReply.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const tokenReply = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(tokenReply.ok(), await tokenReply.text()).toBeTruthy();
  const vocabulary = await tokenReply.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${vocabulary.id}`)).json()).status).toBe("ready");
  const runReply = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: vocabulary.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 16,
    block_size: 128, batch_size: 2, steps: 1, dropout: 0, sample_prompt: "The rain", sampling: "random", seed: 91,
    learning_rate: 0.003, warmup_steps: 0, weight_decay: 0.1, grad_clip: 1,
    eval_interval: 1, eval_iters: 1, checkpoint_interval: 1, save_initial: true,
  } } });
  expect(runReply.ok(), await runReply.text()).toBeTruthy();
  const run = await runReply.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");

  const writes: string[] = [];
  const external: string[] = [];
  const errors: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    external.push(route.request().url());
    return route.abort();
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", event => {
    if (["POST", "PUT", "DELETE"].includes(event.method())) writes.push(`${event.method()} ${new URL(event.url()).pathname}`);
  });
  await page.goto("/settings");
  const toggle = page.getByRole("switch", { name: "Chat API", exact: true });
  await expect(toggle).not.toBeChecked();
  await toggle.press("Space");
  await expect(toggle).toBeChecked();

  const send = page.getByRole("button", { name: "Send test message", exact: true });
  const testForm = page.locator("form").filter({ has: send });
  const chat = testForm.getByRole("link", { name: "Open Chat", exact: true });
  for (const width of widths) for (const theme of themes) {
    await display(page, width, theme);
    await expect(send).toHaveAccessibleDescription(/short connection test requests up to 32 new tokens.*may stop sooner/);
    await expect(chat).toHaveAttribute("href", "/chat");
    await capture(page, testForm, width, theme, "settings-connection-test", info);
  }
  expect(writes).toEqual(["PUT /api/settings"]);
  const response = page.waitForResponse(result => new URL(result.url()).pathname === "/v1/chat/completions" && result.request().method() === "POST");
  await send.press("Enter");
  const reply = await response;
  expect(reply.ok(), await reply.text()).toBeTruthy();
  expect(reply.request().postDataJSON()).toMatchObject({
    model: `lab-${run.id}`, max_tokens: 32, stream: false, messages: [{ role: "user", content: "The rain fell on" }],
  });
  const body = await reply.json();
  expect(body.usage.completion_tokens).toBeLessThanOrEqual(32);
  expect(body.usage.completion_tokens).toBeGreaterThan(0);
  await expect(page.getByRole("heading", { name: `Reply from lab-${run.id}` })).toBeVisible();

  await chat.press("Enter");
  await expect(page).toHaveURL(/\/chat$/);
  await expect(page.getByRole("heading", { name: "Chat", exact: true, level: 1 })).toBeVisible();
  expect(writes).toEqual(["PUT /api/settings", "POST /v1/chat/completions"]);
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
  expect((await request.put("/api/settings", { data: { openai_api: false } })).ok()).toBeTruthy();
  await info.attach("native Settings completion limit", { body: JSON.stringify({
    requested: reply.request().postDataJSON().max_tokens, completed: body.usage.completion_tokens,
    finish: body.choices[0].finish_reason, writes,
  }), contentType: "application/json" });
});

const nativeForecast = `
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from modellab.downloads.service import DownloadService

# Use the production service and estimator with no worker. These are authored
# queue inputs and the estimator’s real output, with no transfer or network access.
with TemporaryDirectory(prefix="modellab-support-test-") as folder:
    downloads = DownloadService(Path(folder), reserve_bytes=0, free_bytes=lambda _: 10**9)
    try:
        downloads.update_settings({"concurrency": 1, "rate_limit_bytes_per_second": 20_000})
        records = [
            ("Orchard notes", "orchard", 120_000),
            ("River survey", "river", 760_000),
            ("Unknown size", "unknown", None),
            ("Waiting behind unknown", "waiting", 800_000),
            ("Paused notes", "paused", 110_000),
        ]
        ids = {}
        for title, stem, size in records:
            created = downloads.start(f"https://example.invalid/{stem}.txt", title, f"{stem}.txt", expected_bytes=size)
            ids[stem] = created["id"]
        downloads.pause(ids["paused"])
        print(json.dumps({"plan": downloads.plan(), "settings": downloads.settings,
                          "lists": downloads.lists(), "detail": downloads.detail(ids["river"])}))
    finally:
        downloads.close()
`;

test("selects matching forecast bars, exact native estimate cells and an existing file detail", async ({ page, baseURL }, info) => {
  test.setTimeout(60_000);
  assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const fixture: { plan: DownloadPlan; lists: DownloadLists; settings: DownloadSettings; detail: DownloadDetailData } =
    JSON.parse(execFileSync("../server/.venv/bin/python", ["-B", "-c", nativeForecast], { encoding: "utf8" }));
  const river = fixture.plan.queue.find(item => item.id === fixture.detail.download.id)!;
  expect(fixture.plan.basis).toBe("limit");
  expect(river).toMatchObject({ starts_in_seconds: 6, finishes_in_seconds: 44, remaining_bytes: 760_000 });
  const receipts: Record<string, unknown> = {
    "/api/downloads": fixture.lists, "/api/downloads/settings": fixture.settings,
    "/api/downloads/plan": fixture.plan, [`/api/downloads/${river.id}`]: fixture.detail,
  };
  const writes: string[] = [];
  const errors: string[] = [];
  const outside: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    const path = new URL(route.request().url());
    if (path.origin !== origin) {
      outside.push(path.origin);
      return route.abort();
    }
    if (route.request().method() === "GET" && path.pathname in receipts)
      return route.fulfill({ json: receipts[path.pathname] });
    return route.fallback();
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", event => {
    if (["POST", "PUT", "DELETE"].includes(event.method())) writes.push(event.url());
  });
  await info.attach("native scheduler-off forecast", { body: JSON.stringify(fixture.plan), contentType: "application/json" });

  for (const width of widths) for (const theme of themes) {
    await page.goto("/downloads");
    await display(page, width, theme);
    const plan = page.getByRole("region", { name: "Download plan" });
    await expect(plan.getByText("Configured speed limit used for estimates", { exact: true })).toBeVisible();
    await expect(plan.getByText("20 kB/s", { exact: true })).toBeVisible();
    const table = plan.getByRole("table", { name: "Transfer forecast by file", exact: true });
    const region = plan.getByRole("region", { name: "Transfer forecast by file", exact: true });
    if (width === 390) {
      await expect(region).toHaveAttribute("tabindex", "0");
      await region.focus();
      await region.press("ArrowRight");
      await expect.poll(async () => region.evaluate(el => el.scrollLeft)).toBeGreaterThan(0);
      await region.press("ArrowLeft");
      await expect.poll(async () => region.evaluate(el => el.scrollLeft)).toBe(0);
    }
    const row = table.getByRole("row", { name: /River survey/ });
    const selected = row.getByRole("button", { name: "Select River survey", exact: true });
    await expect(selected).toHaveAttribute("aria-pressed", "false");
    await selected.press("Enter");
    await expect(selected).toBeFocused();
    await expect(selected).toHaveAttribute("aria-pressed", "true");
    await expect(row).toHaveAttribute("aria-current", "true");
    await expect(selected).toContainText("Selected · 6 s → 44 s");
    for (const expected of ["6 s", "44 s", "760,000"]) await expect(row.getByRole("cell", { name: expected, exact: true })).toBeVisible();
    const bar = selected.locator(".dl-timeline > span");
    await expect(bar).toBeVisible();
    const actual = await bar.evaluate(el => [(el as HTMLElement).style.marginInlineStart, (el as HTMLElement).style.inlineSize]);
    expect(parseFloat(actual[0])).toBeCloseTo(100 * 6 / 44, 3);
    expect(parseFloat(actual[1])).toBeCloseTo(100 * 38 / 44, 3);

    const unknown = table.getByRole("row", { name: /Waiting behind unknown/ });
    await expect(unknown.getByRole("cell", { name: "Unknown", exact: true })).toHaveCount(2);
    await expect(unknown.locator(".dl-timeline")).toHaveCount(0);
    const paused = table.getByRole("row", { name: /Paused notes/ });
    await expect(paused.getByRole("cell", { name: "Outside forecast", exact: true })).toHaveCount(2);
    await expect(paused.locator(".dl-timeline")).toHaveCount(0);
    await capture(page, plan, width, theme, "download-plan", info);

    const detail = row.getByRole("link", { name: "Open details for River survey", exact: true });
    await detail.press("Enter");
    await expect(page).toHaveURL(new RegExp(`/downloads/${river.id}$`));
    await expect(page.getByRole("heading", { name: "River survey", exact: true, level: 1 })).toBeVisible();
  }
  expect(writes).toEqual([]);
  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
});
