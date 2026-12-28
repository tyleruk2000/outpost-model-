/**
 * Train → Run elsewhere (lab-4gh.10, phases 1 to 4) through the real server: the answer
 * comes first, every check opens by keyboard, the export section offers no export (only a
 * Mistral adapter could be exported, and no Mistral run is saved) and lists none, the Mistral
 * section shows its plan and the training commands and starts no download, the page has no sideways scroll at 390 px
 * in either theme, and nothing is sent anywhere: the page asks for nothing from another
 * origin (not even an attempt the content security policy blocks) and makes no write.
 * That the server's route connects to nothing is checked in server/tests/test_remote_run_*.py.
 */
import { expect, test, type Page } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

async function tabTo(page: Page, name: string) {
  for (let presses = 0; presses < 80; presses++) {
    await page.keyboard.press("Tab");
    const focused = await page.evaluate(() => document.activeElement?.textContent?.trim() ?? "");
    if (focused === name) return;
  }
  throw new Error(`Tab never reached "${name}"`);
}

test("says first that only a Mistral adapter could run there, by keyboard, at both widths and themes", async ({ page, baseURL }, info) => {
  const outward: string[] = [];
  const writes: string[] = [];
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  // The lab's content security policy blocks a request to another origin before it reaches
  // page.route, so a blocked attempt is caught here instead: as a request the browser saw,
  // and as the policy's own violation report.
  page.on("request", request => {
    if (new URL(request.url()).origin !== new URL(baseURL!).origin) outward.push(request.url());
  });
  await page.addInitScript(() => document.addEventListener("securitypolicyviolation", event => {
    console.error(`blocked by the content security policy: ${event.blockedURI}`);
  }));
  page.on("console", message => {
    if (message.type() === "error" && /content security policy/i.test(message.text())) outward.push(message.text());
  });
  await page.route("**/*", async route => {
    const request = route.request();
    if (new URL(request.url()).origin !== new URL(baseURL!).origin) {
      outward.push(request.url());
      return route.abort();
    }
    if (!["GET", "HEAD"].includes(request.method())) {
      writes.push(request.method() + " " + new URL(request.url()).pathname);
      return route.abort();
    }
    return route.continue();
  });
  await page.goto("/train/run-elsewhere");
  await expect(page).toHaveTitle("Run an adapter elsewhere · Model lab");
  await expect(page.getByText("Some adapters this lab trains could be exported for Workers AI.", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Run elsewhere", exact: true })).toHaveAttribute("aria-current", "page");
  // Where this sits (phase 5): the path as a flow from the server's steps, each box marked
  // with what this lab's records hold. Another spec may have exported the test adapter or
  // deployed to the stand-in on this server, so the later boxes say either.
  const where = page.locator("section", { has: page.getByRole("heading", { name: "Where this sits", exact: true }) });
  const flow = where.getByRole("group", { name: /From training here to running there/ });
  const boxes = flow.getByRole("button");
  await expect(boxes).toHaveCount(6);
  await expect(boxes.nth(1)).toHaveAccessibleName(/Train the adapter\. Not reached\./);
  await expect(boxes.nth(4)).toHaveAccessibleName(/Send to Cloudflare\. Not reached\./);
  await expect(where).not.toContainText("Nothing has run yet");
  await boxes.first().focus();
  for (let i = 0; i < 4; i++) await page.keyboard.press("ArrowRight");
  await expect(boxes.nth(4)).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(where.getByRole("region", { name: "Details of Send to Cloudflare" })).toContainText("Runs on: Cloudflare.");
  await expect(where.getByRole("link", { name: "Read the guide to running an adapter elsewhere" })).toHaveAttribute("href", "/guides/run-an-adapter-elsewhere");
  const kinds = page.getByRole("table", { name: "The lab's adapters against Workers AI's rules" });
  await expect(kinds.getByRole("row")).toHaveCount(6);
  await expect(kinds.getByText("Cannot run there: wrong base")).toHaveCount(4);
  await expect(kinds.getByText("Meets every stated rule")).toHaveCount(1);
  // Other specs in the same run may have trained adapters on this server, so the part
  // shows either its empty state or what was saved; a saved one is still refused.
  const saved = page.locator("section", { has: page.getByRole("heading", { name: "Your saved adapters", exact: true }) });
  await expect(saved.getByText("No saved adapters yet", { exact: true }).or(saved.getByRole("listitem").first())).toBeVisible();
  await expect(saved.getByText("Meets every stated rule")).toHaveCount(0);

  // Mistral 7B on this computer: the plan and the commands, and nothing downloaded or
  // started (the Download button is the only control here that connects out; it is not pressed).
  const mistralPart = page.locator("section", { has: page.getByRole("heading", { name: "Mistral 7B on this computer", exact: true }) });
  await expect(mistralPart.getByText("Not downloaded", { exact: true })).toBeVisible();
  await expect(mistralPart.getByText(/mistral_lora\/run\.py train --model/)).toBeVisible();
  await expect(mistralPart.getByText("No Mistral runs yet", { exact: true })).toBeVisible();

  // Export (local): no saved adapter can be exported, so no Export button is
  // offered. Another spec may have written an export of the test adapter on this server
  // (run-elsewhere-deploy.spec.ts deletes its own), so the list is empty or shows exports.
  const exportPart = page.locator("section", { has: page.getByRole("heading", { name: "Export (local)", exact: true }) });
  await expect(exportPart.getByText(/No saved adapter can be exported yet, so no Export button is offered/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Export for Workers AI", exact: true })).toHaveCount(0);
  await expect(exportPart.getByText("No exports yet", { exact: true }).or(exportPart.getByText(/^Read back now:/).first())).toBeVisible();
  // Part 4 offers nothing to send until an account ID, a plan and a token are given.
  const deployPart = page.locator("section", { has: page.getByRole("heading", { name: "Deploy and compare (connects out)", exact: true }) });
  await expect(deployPart.getByText(/^No recorded run yet\./)).toBeVisible();
  await expect(deployPart.getByRole("button", { name: "Show what will be sent", exact: true })).toBeDisabled();
  await expect(exportPart.getByText(/^Not verified against Cloudflare: /)).toBeVisible();

  await page.getByRole("link", { name: "Run elsewhere", exact: true }).focus();
  await tabTo(page, "Every check for the chat lesson adapter");
  await page.keyboard.press("Enter");
  const checks = page.getByRole("table", { name: "Checks for Chat lesson adapter" });
  await expect(checks.getByRole("row", { name: /Accepted base/ })).toContainText("Does not meet the rule");
  await expect(checks.getByRole("row", { name: /File size/ })).toContainText("4,587,520 bytes of numbers (worked out)");

  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await noPageOverflow(page, width, `${width} px, ${theme}`);
    await page.screenshot({ path: info.outputPath(`run-elsewhere-${width}-${theme}.png`), fullPage: true });
  }
  expect(outward).toEqual([]);
  expect(writes).toEqual([]);
  expect(errors).toEqual([]);
});
