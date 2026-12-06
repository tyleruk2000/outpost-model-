import { execFileSync } from "node:child_process";
import { expect, test } from "@playwright/test";

/** Two authored exports shaped like Notion's Markdown & CSV ZIP: the second changes one
 * line, adds a page and drops the database and the picture. */
const exportZip = (version: 1 | 2) => execFileSync("../server/.venv/bin/python", ["-c", `
import io,sys,zipfile
s='Station 0123456789abcdef0123456789abcdef'
b=io.BytesIO()
with zipfile.ZipFile(b,'w') as z:
 z.writestr(s+'.md','# Station\\n\\nFalcon has ${version === 1 ? 3 : 5} servers.\\n')
 z.writestr(s+'/Rack 11111111111111111111111111111111.md','# Rack\\n\\nThe north rack holds the servers.\\n')
 if ${version} == 1:
  z.writestr(s+'/Tasks 22222222222222222222222222222222.csv','Name,Status\\nCheck generator,Done\\n')
  z.writestr(s+'/diagram.png',b'image')
 else:
  z.writestr(s+'/Power 33333333333333333333333333333333.md','# Power\\n\\nThe generator runs on diesel.\\n')
sys.stdout.buffer.write(b.getvalue())
`]);

test("a notes export becomes numbered snapshots, the change is shown, and a dataset keeps its snapshot", async ({ page, baseURL }) => {
  const errors: string[] = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());
  await page.goto("/datasets");
  await page.getByRole("button", { name: "Import ZIP", exact: true }).press("Enter");
  const form = page.getByRole("region", { name: "New dataset" });
  const files = form.getByLabel("Choose files", { exact: true });
  await files.setInputFiles({ name: "Station notes.zip", mimeType: "application/zip", buffer: exportZip(1) });
  await expect(page.getByRole("textbox", { name: "Notes collection", exact: true })).toHaveValue("Station notes");
  await page.getByRole("button", { name: "Save snapshot", exact: true }).press("Enter");
  const first = page.getByText(/^Saved as snapshot 1 of Station notes: 2 pages, 1 database/);
  await expect(first).toBeFocused();
  await expect(page.getByText(/first snapshot, so there is nothing to compare/)).toBeVisible();

  await files.setInputFiles({ name: "Station notes.zip", mimeType: "application/zip", buffer: exportZip(2) });
  await expect(page.locator(".notes-snapshot")).toHaveCount(2);
  const second = page.locator(".notes-snapshot").last();
  await second.getByRole("button", { name: "Save snapshot", exact: true }).press("Enter");
  await expect(second.getByText(/^Saved as snapshot 2 of Station notes/)).toBeFocused();
  await expect(second.getByRole("list", { name: "Changes by kind" })).toContainText("1 changed");
  await expect(second.getByRole("list", { name: "Changes by kind" })).toContainText("2 removed");
  await second.getByText("Show the 2 lines that differ").click();
  await expect(second.getByRole("cell", { name: "Falcon has 5 servers.", exact: true })).toBeVisible();
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }
  await second.getByRole("button", { name: "Add selected pages from this snapshot", exact: true }).press("Enter");
  await expect(page.getByText(/^Station notes, snapshot 2 \/ Station 0123456789abcdef0123456789abcdef\.md$/)).toBeVisible();
  await page.getByLabel("Name", { exact: true }).fill("Notes from snapshot 2");
  await page.getByRole("button", { name: "Make dataset", exact: true }).click();
  await page.getByRole("link", { name: "Notes from snapshot 2", exact: true }).click();
  await page.waitForURL(/\/datasets\/[a-f0-9]+/);

  await page.goto("/datasets/one-format");
  const rows = page.getByRole("table", { name: "One saved row per source" });
  await expect(rows.getByRole("row").filter({ hasText: "Notes from snapshot 2" }).first()).toContainText("# Station");
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }
  expect(errors).toEqual([]);
});
