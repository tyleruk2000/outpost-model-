import { expect, test } from "@playwright/test";
import type { Summary } from "../web/src/features/embeddings/api";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { gradingApi, gradingCorpus, gradingNotes } from "./grading-fixture";

test("grades a private corpus by keyboard, keeps the draft, and saves a new version beside the old one", async ({ page, request, baseURL }) => {
  test.setTimeout(60_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  const base = await gradingCorpus(request);

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/embeddings/${base.bundle_id}`);
  await page.getByRole("link", { name: "Grade in the browser", exact: true }).press("Enter");
  const consent = page.getByRole("checkbox", { name: "Show my private passages in full on this screen.", exact: true });
  await consent.focus();
  await page.keyboard.press("Space");
  await expect(page.getByRole("heading", { name: "Grade passages in the browser" })).toBeFocused();
  await expect(page.getByText("No questions yet")).toBeVisible();

  await page.getByText("Add a question", { exact: true }).click();
  await page.getByRole("textbox", { name: "New question", exact: true }).fill("How do I prime the pump?");
  await page.getByRole("combobox", { name: "Family", exact: true }).selectOption("pumps");
  await page.getByRole("button", { name: "Add question", exact: true }).press("Enter");
  const cards = page.getByRole("list", { name: "Passages to grade" }).getByRole("listitem");
  await expect(cards).toHaveCount(3);
  await expect(cards.first()).toContainText(gradingNotes.prime);
  await expect(cards.first()).toBeFocused();
  await page.keyboard.press("3");
  await expect(cards.nth(1)).toBeFocused();
  await page.keyboard.press("0");
  await expect(page.getByText(/^Draft saved on this computer/)).toBeVisible();
  await expect(page.getByText(/^1 of 1 training question is usable: 1 known answer and 1 unrelated passage/)).toBeVisible();
  await expect(cards.first()).toContainText("In training: a known answer.");

  // The draft is on the server: a reload brings the grades back.
  await page.reload();
  await consent.click();
  await expect(cards.first().getByRole("button", { name: "3 · Direct answer", exact: true })).toHaveAttribute("aria-pressed", "true");

  const response = page.waitForResponse(item => new URL(item.url()).pathname === `${gradingApi}/${base.bundle_id}/grading/save`);
  await page.getByRole("button", { name: "Save as a new version", exact: true }).press("Enter");
  const saved = (await (await response).json()).saved as Summary;
  await expect(page.locator("p", { hasText: "Saved as a new version." })).toBeFocused();
  expect(saved.bundle_id).not.toBe(base.bundle_id);
  expect(saved.counts.eligible_training_queries).toBe(1);
  const old = await (await request.get(`${gradingApi}/${base.bundle_id}`)).json() as Summary;
  expect(old.counts.queries).toBe(0);

  await page.getByRole("link", { name: "Open the new version", exact: true }).press("Enter");
  await page.getByRole("checkbox", { name: "Show my private passages in full on this screen.", exact: true }).click();
  await expect(page.getByRole("heading", { name: "How do I prime the pump?" })).toBeVisible();
  for (const theme of ["Light", "Dark"]) {
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 844 });
      await expect.poll(() => page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
    }
  }
  expect(errors).toEqual([]);
});
