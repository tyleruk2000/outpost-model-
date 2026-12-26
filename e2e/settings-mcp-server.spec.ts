/**
 * The MCP server card on Settings and a real request to `/mcp` (lab-lsz.7 phase 2).
 *
 * The request is the one the card's own `curl` example shows, read back from the page and
 * sent by the test (the lab never runs it). Switched off, `/mcp` answers as a path the lab
 * does not have; switched on by keyboard on the card, it lists the four tools, refuses a
 * request that carries an Origin, and the card's log shows both. The card fits 390 px with
 * no page scroll in both themes, and the page itself sends nothing but the switch change.
 */
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

/** The headers and body of the card's curl example, as shown. */
async function shownRequest(page: Page): Promise<{ headers: Record<string, string>; body: string; address: string }> {
  const text = await page.locator(".settings-command").first().innerText();
  const address = /curl -s (\S+)/.exec(text)![1]!;
  const headers = Object.fromEntries([...text.matchAll(/-H '([^:]+): ([^']+)'/g)].map(([, name, value]) => [name!, value!]));
  const body = /-d '(.+)'/.exec(text)![1]!;
  return { headers, body, address };
}

async function post(request: APIRequestContext, path: string, shown: { headers: Record<string, string>; body: string }, extra = {}) {
  return request.post(path, { headers: { ...shown.headers, ...extra }, data: shown.body });
}

test("the MCP server card switches /mcp on and off, and a real request sees each", async ({ page, request, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  expect((await request.put("/api/settings", { data: { mcp_server: false } })).ok()).toBeTruthy();
  const writes: string[] = [];
  const external: string[] = [];
  const errors: string[] = [];
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    external.push(route.request().url());
    return route.abort();
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", event => {
    if (event.method() !== "GET") writes.push(`${event.method()} ${new URL(event.url()).pathname}`);
    if (new URL(event.url()).pathname === "/mcp") writes.push("the page called /mcp");
  });
  await page.goto("/settings");
  const card = page.getByRole("region", { name: "MCP server for other programs" });
  const toggle = card.getByRole("switch", { name: "MCP server", exact: true });
  await expect(toggle).not.toBeChecked();
  await expect(card.getByText("No program has called the MCP server since the lab started")).toBeVisible();
  await expect(card.getByText(`http://127.0.0.1:${new URL(baseURL!).port}/mcp`, { exact: true })).toBeVisible();

  // The example, read from the page, is the request sent below.
  await card.getByText("How to connect a program", { exact: true }).press("Enter");
  await expect(card.getByText(/never runs these commands/)).toBeVisible();
  const shown = await shownRequest(page);
  expect(new URL(shown.address).pathname).toBe("/mcp");

  // Off: the same answer as a path the lab never had.
  const off = await post(request, "/mcp", shown);
  const nowhere = await post(request, "/mcq", shown);
  expect(off.status()).toBe(nowhere.status());
  expect(await off.text()).toBe(await nowhere.text());

  // On, by keyboard.
  await toggle.focus();
  await page.keyboard.press("Space");
  await expect(toggle).toBeChecked();
  await expect(card.getByText("MCP server on", { exact: true })).toBeVisible();
  const on = await post(request, "/mcp", shown);
  expect(on.status(), await on.text()).toBe(200);
  expect((await on.json()).result.tools.map((tool: { name: string }) => tool.name))
    .toEqual(["list_runs", "get_run", "list_datasets", "get_dataset"]);
  expect(on.headers()["access-control-allow-origin"]).toBeUndefined();
  const fromPage = await post(request, "/mcp", shown, { Origin: origin });
  expect(fromPage.status()).toBe(403);

  // The log (read again every 5 seconds while on) shows the call and the refusal.
  const table = card.getByRole("table", { name: "Calls since the lab started" });
  await expect(table.getByRole("row").filter({ hasText: "tools/list" })).toBeVisible();
  await expect(table.getByRole("row").filter({ hasText: /refused.*web pages/ })).toBeVisible();
  await expect(table.getByRole("row").filter({ hasText: "switched on" })).toBeVisible();

  for (const [width, theme] of [[390, "dark"], [390, "light"], [1440, "light"], [1440, "dark"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme });
    await card.scrollIntoViewIfNeeded();
    await noPageOverflow(page, width, `MCP server card at ${width} px, ${theme}`);
    await page.screenshot({ path: test.info().outputPath(`mcp-card-${width}-${theme}.png`) });
  }

  // Off again, by keyboard: /mcp is gone at the next request.
  await toggle.focus();
  await page.keyboard.press("Space");
  await expect(toggle).not.toBeChecked();
  expect((await post(request, "/mcp", shown)).status()).toBe(nowhere.status());

  expect(writes).toEqual(["PUT /api/settings", "PUT /api/settings"]);
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});
