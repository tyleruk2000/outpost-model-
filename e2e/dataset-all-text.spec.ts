import { expect, test } from "@playwright/test";

test("reads both complete saved splits together and returns to the selected page", async ({ page, request, baseURL }, info) => {
  const source = 'Radio 🌙 signals cross the sea. '.repeat(70);
  const chars = Array.from(source), cut = chars.length - Math.floor(chars.length / 10);
  const training = chars.slice(0, cut).join(''), validation = chars.slice(cut).join('');
  const response = await request.post('/api/datasets', { data: { name: 'Complete text fixture', private: true,
    sources: [{ type: 'text', title: 'Radio', text: source }] } });
  expect(response.ok()).toBe(true);
  const { id } = await response.json();
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => new URL(route.request().url()).origin === new URL(baseURL!).origin
    ? route.continue() : route.abort());
  await page.goto(`/datasets/${id}?view=data`);
  await page.getByRole('button', { name: 'Next page', exact: true }).click();
  const savedPage = chars.slice(512, 1024).join('');
  await expect(page.getByLabel('Saved text on this page')).toHaveJSProperty('textContent', savedPage);
  await page.getByRole('button', { name: 'Show all saved text', exact: true }).press('Enter');
  await expect(page.getByLabel('All saved training text')).toHaveJSProperty('textContent', training);
  await expect(page.getByLabel('All saved validation text')).toHaveJSProperty('textContent', validation);
  for (const [width, theme] of [[1440, 'Dark'], [390, 'Light']] as const) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).click();
    await page.getByLabel('All saved training text').scrollIntoViewIfNeeded();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`complete-text-${width}.png`), fullPage: true });
  }
  await page.getByRole('button', { name: 'Back to pages', exact: true }).press('Enter');
  await expect(page.getByLabel('Saved text on this page')).toHaveJSProperty('textContent', savedPage);
  expect(errors).toEqual([]);
});
