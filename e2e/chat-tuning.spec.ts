import { expect, test } from '@playwright/test';
import type { ComparisonResponse, RunEvidence, StepEvidence } from '../web/src/features/tuning/chatTuningApi';

test('fixed local chat training publishes exact readable saved evidence', async ({ page, request, baseURL }, info) => {
  test.skip(process.env.MODELLAB_QWEN_E2E !== '1', 'Requires explicitly configured, verified local Qwen training assets and tools');
  test.setTimeout(1_800_000);
  const initialWrites: string[] = [], writes: string[] = [], outward: string[] = [], errors: string[] = [];
  let readingOnly = false;
  page.on('pageerror', error => errors.push(String(error)));
  await page.route('**/*', route => {
    const current = route.request();
    if (new URL(current.url()).origin !== new URL(baseURL!).origin) { outward.push(current.url()); return route.abort(); }
    if (!['GET', 'HEAD'].includes(current.method())) {
      if (readingOnly) { writes.push(current.url()); return route.abort(); }
      initialWrites.push(new URL(current.url()).pathname);
    }
    return route.continue();
  });
  async function clickAction(name: string, path: string) {
    const button = page.getByRole('button', { name, exact: true });
    await expect(button).toBeEnabled();
    const response = page.waitForResponse(response => new URL(response.url()).pathname === path && response.request().method() === 'POST', { timeout: 120_000 });
    await button.press('Enter');
    const result = await response;
    expect(result.ok(), await result.text()).toBeTruthy();
    return result.json();
  }
  await page.goto('/train/chat-tuning');
  const assets = await clickAction('Use a verified local copy', '/api/chat-tuning/assets/use-local');
  expect(assets.status).toBe('ready');
  await expect(page.getByRole('button', { name: 'Check training device', exact: true })).toBeEnabled();
  await page.getByRole('combobox', { name: 'Training device', exact: true }).selectOption('cpu');
  await clickAction('Check training device', '/api/chat-tuning/devices/check');
  await clickAction('Prepare authored examples', '/api/chat-tuning/prepare');
  await expect(page.getByRole('button', { name: 'Start training', exact: true })).toBeEnabled();
  const run = await clickAction('Start training', '/api/chat-tuning/runs');
  expect(initialWrites).toEqual(['/api/chat-tuning/assets/use-local', '/api/chat-tuning/devices/check', '/api/chat-tuning/prepare', '/api/chat-tuning/runs']);
  readingOnly = true;
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status,
    { timeout: 1_700_000, intervals: [200, 500, 1000] }).toBe('finished');
  const meta: RunEvidence = await (await request.get(`/api/chat-tuning/runs/${run.id}`)).json();
  expect(meta.saved_steps).toEqual([0, 1, 4, 8, 12]);
  expect(meta.comparison_status).toBe('complete');
  const step: StepEvidence = await (await request.get(`/api/chat-tuning/runs/${run.id}/steps/1?revision=${meta.revision}`)).json();
  const comparison: ComparisonResponse = await (await request.get(`/api/chat-tuning/runs/${run.id}/comparison`)).json();
  expect(comparison.status).toBe('available');
  expect(comparison.result).not.toBeNull();
  const target = step.targets[0]!;
  await page.goto(`/train/chat-tuning?run=${run.id}&step=1&mode=inspect&position=${target.target_position}`);
  const saved = page.getByRole('region', { name: 'Saved step evidence', exact: true });
  await expect(saved.getByRole('heading', { name: 'Saved step 1', exact: true })).toBeVisible();
  await expect(saved).toContainText(`token ID ${step.row!.input_ids[target.target_position]}`);
  await expect(saved).toContainText(`Measured target probability: ${target.probability}; negative log probability: ${target.nll}.`);
  const operands = saved.getByRole('table', { name: 'Measured update operands' });
  for (const [name, value] of [['Weight before', step.checkpoint.capture!.before], ['Raw gradient', step.checkpoint.capture!.raw_gradient], ['Weight after', step.checkpoint.capture!.after]] as const) {
    await expect(operands.getByRole('row').filter({ has: page.getByRole('rowheader', { name, exact: true }) }).getByRole('cell')).toHaveText(String(value));
  }
  for (const item of comparison.result!.cases) {
    await page.getByRole('combobox', { name: 'Held-back case', exact: true }).selectOption(item.id);
    for (const [title, arm] of [['Original base', item.base], ['Base with saved adapter', item.tuned]] as const) {
      const region = page.getByRole('region', { name: title, exact: true });
      await expect(region).toContainText('Reply status: ' + arm.status);
      if (arm.reply !== null) await expect.poll(() => region.locator('blockquote').textContent()).toBe(arm.reply);
    }
  }
  for (const width of [1440, 390]) for (const theme of ['Light', 'Dark']) for (const mode of ['Learn', 'Explore', 'Inspect']) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).press('Enter');
    await page.getByRole('navigation', { name: 'Lesson depth' }).getByRole('link', { name: mode, exact: true }).press('Enter');
    await expect(page.getByRole('combobox', { name: 'Saved step', exact: true })).toHaveValue('1');
    await expect(page.getByRole('heading', { name: 'Saved step 1', exact: true })).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`saved-${width}-${theme}-${mode}.png`), fullPage: true });
  }
  expect(writes).toEqual([]); expect(outward).toEqual([]); expect(errors).toEqual([]);
});
