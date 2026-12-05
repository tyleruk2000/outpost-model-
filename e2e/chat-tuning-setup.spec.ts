import { expect, test } from '@playwright/test';

test('chat lesson opens passively through the real API at both widths and themes', async ({ page, baseURL }, info) => {
  const outward: string[] = [];
  const writes: string[] = [];
  await page.route('**/*', async route => {
    const request = route.request();
    if (new URL(request.url()).origin !== new URL(baseURL!).origin) {
      outward.push(request.url());
      return route.abort();
    }
    if (!['GET', 'HEAD'].includes(request.method())) {
      writes.push(request.method() + ' ' + new URL(request.url()).pathname);
      return route.abort();
    }
    return route.continue();
  });
  await page.goto('/train/chat-tuning');
  await expect(page).toHaveTitle('Fine-tune a chat model · Model lab');
  await expect(page.getByRole('button', { name: 'Refresh local readiness', exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Start training', exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Prepare authored examples', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Check training device', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Download the training model', exact: true })).toBeDisabled();
  for (const width of [1440, 390]) for (const theme of ['Light', 'Dark']) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).press('Enter');
    const stage = page.getByRole('button', { name: 'Answer targets', exact: true });
    await stage.focus();
    await stage.press('Enter');
    await expect(stage).toHaveAttribute('aria-pressed', 'true');
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`chat-setup-${width}-${theme}.png`), fullPage: true });
  }
  const setup = page.waitForResponse(response => response.url().endsWith('/api/chat-tuning/setup'));
  await page.getByRole('button', { name: 'Refresh local readiness', exact: true }).press('Enter');
  expect((await setup).status()).toBe(200);
  expect(writes).toEqual([]);
  expect(outward).toEqual([]);
});
