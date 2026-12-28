import { expect, test } from "@playwright/test";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { noPageOverflow } from "./helpers/layout";
import { WIDER } from "./widen-text";

// A bench the server's own code made (server/tests/test_edge_fixture.py), placed in the
// lab's data folder as the bench store keeps one: `<data>/edge/<id>/bench.json`. Its runs
// are not in this lab, so the page says so and still opens the bench.
const fixture = JSON.parse(readFileSync(new URL("../web/src/features/edge/edgeFixture.json", import.meta.url), "utf8"));
const bench = fixture.bench;

test("opens a saved bench by keyboard at both widths in both themes, sends nothing it should not, and draws the bench's own figures", async ({ page, baseURL }, info) => {
  test.setTimeout(120_000);
  const folder = join(process.env.MODELLAB_E2E_DATA!, "edge", bench.id);
  mkdirSync(folder, { recursive: true, mode: 0o700 });
  writeFileSync(join(folder, "bench.json"), JSON.stringify(bench), { mode: 0o600 });
  try {
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => {
      // The bench's runs are not in this lab, so reading their vocabulary is refused; the page falls back to token IDs.
      if (message.type() === "error" && !/status of 404/.test(message.text())) errors.push(message.text());
    });
    const sent: { method: string; path: string; body: string }[] = [];
    page.on("request", request => {
      const url = new URL(request.url());
      sent.push({ method: request.method(), path: url.pathname + url.search, body: request.postData() ?? "" });
    });
    await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());

    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.goto(`/edge?bench=${bench.id}`);
    await expect(page).toHaveTitle("Speed, size and quality · Model lab");
    const main = page.getByRole("main");
    await expect(main.getByRole("table", { name: /^The ladder of 32-bit \(as trained\)/ })).toBeVisible();
    await expect(main.getByText(/This run is no longer in the lab; the bench still opens/).first()).toBeVisible();

    // The round trip is the person's own figure: typed by keyboard, added in the page, never sent.
    const field = main.getByRole("spinbutton", { name: "Your round trip in milliseconds" });
    await field.focus();
    await page.keyboard.type("47.5");
    await expect(main.getByRole("rowheader", { name: "The network between the person and the machine" }).locator("xpath=..")).toContainText("47.5 ms");
    // The sum is worked out in the page, labelled as the person's figure added to a measurement.
    await expect(main.getByRole("rowheader", { name: "The wait for the first token if the machine were that far away" }).locator("xpath=.."))
      .toContainText("Worked out from your figure and the bench’s measurement (a sum)");

    // Choosing another variant's ladder by keyboard redraws it from the same bench.
    const variant = main.getByRole("combobox", { name: "Variant to draw" });
    await variant.focus();
    await variant.selectOption("int4-storage");
    await expect(main.getByRole("table", { name: /^The ladder of 4-bit storage/ })).toBeVisible();

    for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
      await page.setViewportSize({ width, height: 1000 });
      await page.getByRole("button", { name: theme, exact: true }).press("Enter");
      await noPageOverflow(page, width);
      await page.screenshot({ path: info.outputPath(`edge-${width}-${theme}.png`), fullPage: true });
    }

    expect(sent.filter(request => request.path.includes("ollama") || request.path.startsWith("/api/agents")), "nothing asks Ollama on opening").toEqual([]);
    expect(sent.filter(request => request.method !== "GET" && request.path.startsWith("/api/")), "opening and typing a round trip send nothing but reads").toEqual([]);
    expect(sent.filter(request => request.path.includes("47.5") || request.body.includes("47.5")), "the typed round trip is never sent").toEqual([]);
    expect(errors).toEqual([]);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

// The benches recorded on the owner's Mac (scripts/record_edge_evidence.py): with no bench of
// the person's own, the page opens one, labelled with its machine, date and load, and fits
// 390 px in both themes, with wider text and at twice the text size.
const evidence = JSON.parse(readFileSync(new URL("../web/src/features/edge/edgeEvidence.json", import.meta.url), "utf8"));
const TWICE = "html { font-size: 200% !important; }";

test("opens the recorded example with its machine, date and load when no bench is saved, and fits every width and text size", async ({ page }, info) => {
  test.setTimeout(120_000);
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/edge");
  const main = page.getByRole("main");
  const name = new RegExp(`^Recorded on ${evidence.machine.label}`);
  const heading = main.getByRole("heading", { name });
  await expect(heading).toBeVisible();
  // The inner locator of "has" is matched inside each section, so it starts from the section, not from main.
  const note = main.locator("section", { has: page.getByRole("heading", { name }) });
  await expect(note).toContainText(`was ${evidence.benches[0].load_before[0]} when the bench started`);
  await expect(note).toContainText("They are not this computer’s best times");
  await expect(main.getByRole("table", { name: /^The ladder of 32-bit \(as trained\)/ })).toBeVisible();
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await noPageOverflow(page, width, `recorded, ${width} px, ${theme}`);
    await page.screenshot({ path: info.outputPath(`edge-recorded-${width}-${theme}.png`), fullPage: true });
  }
  for (const [name, css] of [["wider text", WIDER], ["twice the text size", TWICE], ["wider text at twice the size", `${WIDER}\n${TWICE}`]] as const) {
    const tag = await page.addStyleTag({ content: css });
    await noPageOverflow(page, 390, `recorded, ${name}`);
    if (name === "twice the text size") await page.screenshot({ path: info.outputPath("edge-recorded-390-twice.png"), fullPage: true });
    await tag.evaluate(node => node.remove());
  }
  expect(errors).toEqual([]);
});
