/**
 * Keyboard focus is not dropped on the page body when the button just pressed is disabled
 * while its request runs (lab-j04, `web/src/components/focusKeeper.ts`). Seen in Chrome on
 * 25 December 2026: after Settings' Preview deletion, focus was on the body until the
 * preview arrived, and stayed there if it was refused.
 */

import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

test("keeps focus beside a pressed button while it waits, and gives it back when the button returns", async ({ page, request }) => {
  const system = await request.get("/api/system");
  assertDisposableDataDir((await system.json()).data_dir);
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  let release: () => void = () => {};
  let refuse = true;
  await page.route("**/api/settings/reset-preview", async route => {
    await new Promise<void>(resolve => { release = resolve; });
    if (refuse) await route.fulfill({ status: 500, contentType: "application/json",
      body: JSON.stringify({ error: { code: "test_refusal", message: "Refused by the test.", hint: null } }) });
    else await route.continue();
  });
  await page.goto("/settings");
  const button = page.getByRole("button", { name: "Preview deletion", exact: true });
  const focused = () => page.evaluate(() => {
    const active = document.activeElement;
    return { body: active === document.body, holdsButton: !!active?.querySelector("[data-action='settings.reset.preview']"),
      held: active?.hasAttribute("data-focus-held") ?? false };
  });

  // Refused: focus waits beside the button, then returns to it.
  await button.focus();
  await button.press("Enter");
  await expect(button).toBeDisabled();
  await expect.poll(focused).toEqual({ body: false, holdsButton: true, held: true });
  release();
  await expect(page.getByText("Refused by the test.")).toBeVisible();
  await expect(button).toBeEnabled();
  await expect(button).toBeFocused();
  await expect.poll(() => page.locator("[data-focus-held]").count()).toBe(0);

  // Accepted: the preview's confirmation box takes focus, as before.
  refuse = false;
  await button.press("Enter");
  await expect.poll(focused).toEqual({ body: false, holdsButton: true, held: true });
  release();
  await expect(page.getByRole("textbox")).toBeFocused();
  await expect.poll(() => page.locator("[data-focus-held]").count()).toBe(0);
  expect(errors).toEqual([]);
});
