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
  page.on("pageerror", e => errors.push(e.message));
  page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin
    ? route.continue() : route.abort());
  await page.goto('/datasets');
  await page.getByRole('button', { name: 'New dataset', exact: true }).click();
  await page.getByRole('combobox', { name: 'Source type', exact: true }).selectOption('upload');
  await page.getByLabel('Choose files').setInputFiles({ name: 'Notion.zip', mimeType: 'application/zip', buffer: zip });
  await expect(page.getByLabel('Include Notes/Radio.md')).toBeChecked();
  await expect(page.getByText('Unsupported attachment; no text is extracted from this file.')).toBeVisible();
  for (const [width, theme] of [[1440, 'Dark'], [390, 'Light']] as const) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).click();
    await page.getByRole('region', { name: 'Files inside ZIP' }).scrollIntoViewIfNeeded();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`zip-${width}.png`), fullPage: true });
  }
  await page.getByLabel('Include Other/Radio.md').press('Space');
  await page.getByRole('button', { name: 'Add 1 selected file' }).press('Enter');
  await expect(page.getByText('Notion.zip / Notes/Radio.md', { exact: true })).toBeVisible();
  await page.getByLabel('Name', { exact: true }).fill('ZIP notes fixture');
  await page.getByRole('button', { name: 'Make dataset', exact: true }).click();
  await page.getByRole('link', { name: 'ZIP notes fixture', exact: true }).click();
  await page.waitForURL(/\/datasets\/[a-f0-9]+/);
  await page.getByRole('link', { name: 'View data', exact: true }).click();
  await expect(page.getByLabel('Saved text on this page')).toContainText('A radio sends a signal.');
  await page.goto('/settings');
  await expect(page.getByRole('heading', { name: 'Delete lab data' })).toBeVisible();
  await page.getByRole('button', { name: 'Preview deletion' }).click();
  await expect(page.getByRole('button', { name: 'Permanently delete lab data' })).toBeDisabled();
  expect(errors).toEqual([]);
});
