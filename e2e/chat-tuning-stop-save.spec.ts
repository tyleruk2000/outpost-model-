/**
 * A chat lesson run stopped at step 6, between the recipe's saves, in a real browser
 * against the real lab. A lesson run needs the Qwen bundle, so the run's reads are
 * answered from the web tests' recorded server replies with the saved steps of a run
 * stopped after update 6 (tuning/chat_run.drive saves that step at Stop).
 */
import { readFileSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';
import { overflow, widenText } from './widen-text';

const f = JSON.parse(readFileSync(new URL('../web/src/features/tuning/contractExamples.test.json', import.meta.url), 'utf-8'));
const id: string = f.run_evidence.run_id;
const stopSaved = { ...f.step_evidence, checkpoint: { ...f.step_evidence.checkpoint, step: 6, next_cursor: 6, capture: null,
  capture_unavailable_reason: 'The selected step has no nominated coordinate capture.' } };

async function serve(page: Page, baseURL: string) {
  const writes: string[] = [], outward: string[] = [];
  await page.route('**/*', async route => {
    const request = route.request(), url = new URL(request.url());
    if (url.origin !== new URL(baseURL).origin) { outward.push(request.url()); return route.abort(); }
    const answers: Record<string, unknown> = {
      [`/api/chat-tuning/runs/${id}`]: { ...f.run_evidence, saved_steps: [0, 1, 4, 6] },
      [`/api/chat-tuning/runs/${id}/steps/6`]: stopSaved,
      [`/api/chat-tuning/runs/${id}/comparison`]: f.comparison_pending,
      [`/api/runs/${id}`]: { id, kind: 'chat_tuning', status: 'stopped', step: 6, checkpoints: [0, 1, 4, 6], config: {}, snapshots: [], error: null },
    };
    if (request.method() !== 'GET') { writes.push(url.pathname); return route.abort(); }
    if (url.pathname in answers) return route.fulfill({ json: answers[url.pathname] });
    if (url.pathname.includes('/export')) { writes.push(url.pathname); return route.abort(); }
    return route.continue();
  });
  return { writes, outward };
}

test('a save made at Stop is labelled, offers Continue and no export, at both widths and themes', async ({ page, baseURL }, info) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(String(error)));
  const { writes, outward } = await serve(page, baseURL!);
  await page.goto(`/train/chat-tuning?run=${id}`);
  const select = page.getByRole('combobox', { name: 'Saved step' });
  await select.focus();
  await select.selectOption('6');
  await expect(page.getByText('The latest save is step 6, saved when Stop was pressed.', { exact: false })).toBeVisible();
  await expect(page.getByText('Step 6 was saved when Stop was pressed; the recipe’s schedule has no save here.')).toBeVisible();
  await expect(page.getByText(/Only the recipe’s scheduled saves \(steps 0, 1, 4, 8 and 12\) can be exported/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Continue from latest save', exact: true })).toBeVisible();
  for (const width of [1440, 390]) for (const theme of ['Light', 'Dark']) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).press('Enter');
    await expect.poll(() => overflow(page, width)).toBeNull();
    await page.screenshot({ path: info.outputPath(`stop-save-${width}-${theme}.png`), fullPage: true });
  }
  expect(writes).toEqual([]);
  expect(outward).toEqual([]);
  expect(errors).toEqual([]);
});

test('a save made at Stop stays within 390 px when text is wider', async ({ page, baseURL }) => {
  await widenText(page);
  await serve(page, baseURL!);
  await page.setViewportSize({ width: 390, height: 1000 });
  await page.goto(`/train/chat-tuning?run=${id}&step=6`);
  await expect(page.getByText('Step 6 was saved when Stop was pressed; the recipe’s schedule has no save here.')).toBeVisible();
  await expect.poll(() => overflow(page, 390)).toBeNull();
});
