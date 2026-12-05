/** Real-server passive coverage, ready for root route registration.
 * This does not admit a model or claim numerical/browser training acceptance.
 * The joined, approved-source training/Stop/Continue/comparison proof remains separate.
 */
import { expect, test } from '@playwright/test';

test('local model page stays passive and shows the fresh-server empty state', async ({ page, baseURL }) => {
  const writes: string[] = [];
  const errors: string[] = [];
  page.on('request', request => {
    if (request.method() === 'POST') writes.push(new URL(request.url()).pathname);
  });
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());
  await page.goto('/train/fine-tune?origin=local');
  await expect(page.getByRole('heading', { name: 'Fine-tune a local GPT-2 model', exact: true })).toBeVisible();
  await expect(page.getByText('No configured local model sources')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Scan local model', exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'Refresh source status', exact: true }).press('Enter');
  await expect(page.getByText('No configured local model sources')).toBeVisible();
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 1000 });
    for (const theme of ['Light', 'Dark']) {
      await page.getByRole('button', { name: theme, exact: true }).press('Enter');
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    }
  }
  await page.getByRole('button', { name: 'Saved lab model', exact: true }).press('Enter');
  await expect(page.getByRole('heading', { name: 'Fine-tune a saved model', exact: true })).toBeVisible();
  expect(writes).toEqual([]);
  expect(errors).toEqual([]);
});
