import { execFileSync } from "node:child_process";
import { expect, test } from "@playwright/test";

const zip = execFileSync("../server/.venv/bin/python", ["-c", `
import io,sys,zipfile
b=io.BytesIO()
with zipfile.ZipFile(b,'w') as z:
 z.writestr('Notes/Radio.md','A radio sends a signal. '*30)
 z.writestr('Other/Radio.md','Do not include this page.')
 z.writestr('photo.png',b'image')
sys.stdout.buffer.write(b.getvalue())
`]);

test("ZIP selection makes a real dataset and Settings offers safe deletion preview", async ({ page, baseURL }, info) => {
  const errors: string[] = [];
  const posts: string[] = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
  page.on("request", request => { if (request.method() === "POST") posts.push(new URL(request.url()).pathname); });
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin
    ? route.continue() : route.abort());
  await page.goto('/datasets');
  await expect(page).toHaveTitle("Datasets · Model lab");
  const importZip = page.getByRole("button", { name: "Import ZIP", exact: true });
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await expect(importZip).toBeInViewport();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
      await page.screenshot({ path: info.outputPath(`zip-entry-${width}-${theme.toLowerCase()}.png`) });
    }
  }
  await importZip.press("Enter");
  const form = page.getByRole("region", { name: "New dataset" });
  const files = form.getByLabel("Choose files", { exact: true });
  await expect(form.getByRole("combobox", { name: "Source type", exact: true })).toHaveValue("upload");
  await expect(files).toBeFocused();
  await expect(files).toBeInViewport();
  await form.getByRole("button", { name: "Cancel", exact: true }).press("Enter");
  await expect(importZip).toBeFocused();
  await importZip.press("Space");
  await expect(files).toBeFocused();
  expect(posts).toEqual([]);
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await page.screenshot({ path: info.outputPath("zip-uploader-focused-390-dark.png") });
  }
  await files.setInputFiles({ name: 'Notion.zip', mimeType: 'application/zip', buffer: zip });
  await expect(page.getByRole('row').filter({ has: page.getByRole('rowheader', { name: 'Notes/Radio.md', exact: true }) }).getByRole('checkbox', { name: 'Include Notes/Radio.md', exact: true })).toBeChecked();
  await expect(page.getByText('Unsupported attachment; no text is extracted from this file.')).toBeVisible();
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).click();
    await page.getByRole('region', { name: 'Files inside ZIP' }).scrollIntoViewIfNeeded();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
      await page.screenshot({ path: info.outputPath(`zip-contents-${width}-${theme.toLowerCase()}.png`) });
    }
  }
  await page.getByRole('row').filter({ has: page.getByRole('rowheader', { name: 'Other/Radio.md', exact: true }) }).getByRole('checkbox', { name: 'Include Other/Radio.md', exact: true }).press('Space');
  await page.getByRole('button', { name: 'Add 1 selected file', exact: true }).press('Enter');
  await expect(page.getByText('Notion.zip / Notes/Radio.md', { exact: true })).toBeVisible();
  await page.getByLabel('Name', { exact: true }).fill('ZIP notes fixture');
  await page.getByRole('button', { name: 'Make dataset', exact: true }).click();
  await page.getByRole('link', { name: 'ZIP notes fixture', exact: true }).click();
  await page.waitForURL(/\/datasets\/[a-f0-9]+/);
  await page.getByRole('link', { name: 'View data', exact: true }).click();
  await expect(page.getByLabel('Saved text on this page')).toContainText('A radio sends a signal.');
  await page.goto('/settings');
  await expect(page.getByRole('heading', { name: 'Delete lab data' })).toBeVisible();
  await page.getByRole('button', { name: 'Preview deletion', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Permanently delete lab data', exact: true })).toBeDisabled();
  expect(errors).toEqual([]);
});
