/**
 * The export section of a saved chat lesson step, in a real browser against the real
 * lab. A lesson run needs the Qwen bundle, so the saved run's reads are answered from
 * the web tests' recorded server replies, and the export status is the one the server
 * returned for the real export of run 477ead963295, step 12, on 6 December 2026.
 * Nothing here runs Ollama: Preview is answered by the test, and Import is never sent.
 */
import { readFileSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';
import { overflow, widenText } from './widen-text';

const read = (name: string) => JSON.parse(readFileSync(new URL(`../web/src/features/tuning/${name}`, import.meta.url), 'utf-8'));
const f = read('contractExamples.test.json');
const real = read('exportStatus.test.json');
const id: string = f.run_evidence.run_id;
const exportPath = `/api/chat-tuning/runs/${id}/steps/1/export`;
const plan = { name: real.ollama.name, exists: false, host: '127.0.0.1:11434', gguf: '/x/merged-f16.gguf', bytes: 1198182240,
  sha256: real.convert.files['merged-f16.gguf'].sha256, remove: 'ollama rm ' + real.ollama.name,
  modelfile: '# Qwen3-0.6B (Apache-2.0) changed by Model lab\nFROM ../gguf/merged-f16.gguf\nPARAMETER temperature 0\n' };
const missing = { ...real, verified: false, merge: { state: 'absent' }, convert: { state: 'absent' }, reference: { state: 'absent' },
  ollama_check: { state: 'absent' }, tools: { ...real.tools, state: 'missing', reason: 'No llama.cpp checkout in this folder.', reference: false } };

async function serve(page: Page, baseURL: string, status: unknown) {
  const writes: string[] = [], outward: string[] = [];
  await page.route('**/*', async route => {
    const request = route.request(), url = new URL(request.url());
    if (url.origin !== new URL(baseURL).origin) { outward.push(request.url()); return route.abort(); }
    const answers: Record<string, unknown> = {
      [`/api/chat-tuning/runs/${id}`]: { ...f.run_evidence, saved_steps: [0, 1] },
      [`/api/chat-tuning/runs/${id}/steps/1`]: f.step_evidence,
      [`/api/chat-tuning/runs/${id}/comparison`]: f.comparison_pending,
      [`/api/runs/${id}`]: { id, kind: 'chat_tuning', status: 'finished', step: 12, checkpoints: [0, 1], config: {}, snapshots: [], error: null },
      [exportPath]: { ...(status as object), step: 1 },
    };
    if (request.method() === 'POST') {
      writes.push(url.pathname);
      if (url.pathname === exportPath + '/ollama-preview') return route.fulfill({ json: plan });
      return route.abort();
    }
    if (url.pathname in answers) return route.fulfill({ json: answers[url.pathname] });
    return route.continue();
  });
  return { writes, outward };
}

test('a saved step shows its three export steps, previews by keyboard and never imports on its own', async ({ page, baseURL }, info) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(String(error)));
  const { writes, outward } = await serve(page, baseURL!, real);
  await page.goto(`/train/chat-tuning?run=${id}&step=1`);
  const section = page.getByRole('region', { name: 'Export step 1 to Ollama' });
  await expect(section.getByText('Verified for Ollama.')).toBeVisible();
  await expect(section.getByRole('list', { name: 'The three export steps' }).locator(':scope > li')).toHaveCount(3);
  await expect(section.getByText(/1,198,182,240 bytes · 16 of 16 checks passed/).first()).toBeVisible();
  for (const width of [1440, 390]) for (const theme of ['Light', 'Dark']) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).press('Enter');
    await expect.poll(() => overflow(page, width)).toBeNull();
    await section.scrollIntoViewIfNeeded();
    await page.screenshot({ path: info.outputPath(`export-${width}-${theme}.png`), fullPage: true });
  }
  expect(writes).toEqual([]);
  const preview = page.getByRole('button', { name: 'Preview import', exact: true });
  await preview.focus();
  await page.keyboard.press('Enter');
  const plan_ = page.getByRole('region', { name: 'Import preview' });
  await expect(plan_.getByText(real.ollama.name, { exact: true })).toBeVisible();
  await expect(plan_.getByText(/copied into your Ollama store/)).toBeVisible();
  await expect(plan_.getByText('ollama rm ' + real.ollama.name, { exact: true })).toBeVisible();
  const importButton = plan_.getByRole('button', { name: 'Import into Ollama', exact: true });
  await importButton.focus();
  await expect(importButton).toBeFocused();
  await expect.poll(() => overflow(page, 390)).toBeNull();
  await page.screenshot({ path: info.outputPath('export-preview-390.png'), fullPage: true });
  expect(writes).toEqual([exportPath + '/ollama-preview']);
  expect(outward).toEqual([]);
  expect(errors).toEqual([]);
});

test('with no export and no converter the step says exactly what to run, within 390 px when text is wider', async ({ page, baseURL }, info) => {
  await widenText(page);
  const { writes } = await serve(page, baseURL!, missing);
  await page.setViewportSize({ width: 390, height: 1000 });
  await page.goto(`/train/chat-tuning?run=${id}&step=1`);
  const section = page.getByRole('region', { name: 'Export step 1 to Ollama' });
  await expect(section.getByText('The converter is not on this computer.')).toBeVisible();
  await expect(section.getByText(real.commands.tools, { exact: true })).toBeVisible();
  await expect(section.getByRole('button', { name: 'Preview import', exact: true })).toBeDisabled();
  await expect.poll(() => overflow(page, 390)).toBeNull();
  await page.screenshot({ path: info.outputPath('export-missing-390-wide.png'), fullPage: true });
  expect(writes).toEqual([]);
});

test('the verified export stays within 390 px when text is wider', async ({ page, baseURL }) => {
  await widenText(page);
  await serve(page, baseURL!, real);
  await page.setViewportSize({ width: 390, height: 1000 });
  await page.goto(`/train/chat-tuning?run=${id}&step=1`);
  await expect(page.getByRole('region', { name: 'Export step 1 to Ollama' }).getByText('Verified for Ollama.')).toBeVisible();
  await expect.poll(() => overflow(page, 390)).toBeNull();
});
