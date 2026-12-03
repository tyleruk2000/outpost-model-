/** Opt-in actual isolated API/model flow. No mocks and no owner-data listener. */
import { expect, test } from '@playwright/test';
import { readFileSync, writeFileSync, realpathSync, lstatSync } from 'node:fs';
import { join, basename } from 'node:path';

test('local GPT-2 actions produce exact saved comparison through the browser', async ({ page, request, baseURL }, info) => {
  test.skip(process.env.MODELLAB_GPT2_BROWSER_ACCEPTANCE !== '1', 'Requires the reviewed disposable acceptance instance');
  test.setTimeout(1_800_000);
  const workspace = realpathSync(process.env.MODELLAB_GPT2_ACCEPTANCE_WORKSPACE!);
  expect(basename(workspace)).toMatch(/^modellab-gpt2-acceptance-[A-Za-z0-9_-]{8,64}$/);
  const data = join(workspace, 'data');
  const identity = lstatSync(data);
  const marker = readFileSync(join(workspace, 'acceptance.json'));
  const origin = new URL(baseURL!).origin;
  expect(new URL(baseURL!).hostname).toBe('127.0.0.1');
  async function sameLab() {
    const current = lstatSync(data);
    expect([current.dev, current.ino]).toEqual([identity.dev, identity.ino]);
    expect(readFileSync(join(workspace, 'acceptance.json')).equals(marker)).toBeTruthy();
    const response = await request.get('/api/system');
    expect(response.ok()).toBeTruthy();
    const system = await response.json();
    expect(system.network).toBe(false);
    expect(realpathSync(system.data_dir)).toBe(data);
  }
  await sameLab();
  const errors: string[] = [], outward: string[] = [], passiveWrites: string[] = [];
  let readOnly = true;
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const action = route.request();
    if (new URL(action.url()).origin !== origin) { outward.push(action.url()); return route.abort(); }
    if (!['GET', 'HEAD'].includes(action.method())) {
      if (readOnly) { passiveWrites.push(action.url()); return route.abort(); }
      await sameLab();
    }
    return route.continue();
  });
  await page.goto('/train/fine-tune?origin=local');
  await expect(page.getByRole('heading', { name: 'Fine-tune a local GPT-2 model', exact: true })).toBeVisible();
  await expect(page.getByText('Isolated acceptance lab.', { exact: false }).first()).toBeVisible();
  await page.getByRole('combobox', { name: 'Local model source', exact: true }).selectOption('development');
  const datasets = await (await request.get('/api/datasets')).json();
  const dataset = datasets.find((value: { name: string; status: string }) => value.name === 'Authored GPT-2 acceptance' && value.status === 'ready');
  expect(dataset).toBeTruthy();
  await page.getByRole('combobox', { name: 'Prose dataset', exact: true }).selectOption(dataset.id);
  expect(passiveWrites).toEqual([]);
  readOnly = false;
  async function action(name: string, path: string) {
    await sameLab();
    const button = page.getByRole('button', { name, exact: true });
    await expect(button).toBeEnabled();
    const pending = page.waitForResponse(response => new URL(response.url()).pathname === path && response.request().method() === 'POST', { timeout: 120_000 });
    await button.press('Enter');
    const response = await pending;
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  }
  async function job(name: string, kind: string, consent: string) {
    await page.getByRole('checkbox', { name: consent, exact: true }).check();
    const submitted = await action(name, `/api/fine-tuning/gpt2/${kind}`);
    let result: any;
    await expect.poll(async () => {
      result = await (await request.get(`/api/fine-tuning/gpt2/jobs/${submitted.job_id}?confirm_private=true`)).json();
      if (['failed', 'cancelled', 'interrupted'].includes(result.status)) throw new Error(JSON.stringify(result));
      return result.status;
    }, { timeout: 300_000, intervals: [250, 500, 1000] }).toBe('complete');
    return result.result;
  }
  await job('Scan local model', 'scan', 'Allow private files for this scan');
  await job('Admit this model', 'admit', 'Allow private files for this admission');
  const prepared = await job('Prepare prose targets', 'prepare', 'Allow private files for this preparation');
  await expect(page.getByRole('region', { name: 'Prepared prose targets' })).toContainText(`${prepared.validation_targets} held-back targets`);
  await page.getByRole('spinbutton', { name: 'Updates', exact: true }).fill('3');
  await page.getByRole('checkbox', { name: 'Allow private files for this new run', exact: true }).check();
  const run = await action('Start new GPT-2 run', '/api/fine-tuning/gpt2/runs');
  await expect.poll(async () => {
    const current = await (await request.get(`/api/runs/${run.id}`)).json();
    if (['failed', 'stopped', 'interrupted'].includes(current.status)) throw new Error(JSON.stringify(current));
    return current.status;
  }, { timeout: 1_000_000, intervals: [250, 500, 1000] }).toBe('finished');
  const child = page.getByRole('region', { name: 'GPT-2 saved child', exact: true });
  await expect(child).toContainText('finished · 3 of 3 updates.');
  await expect(child.getByRole('button', { name: 'Stop GPT-2 run', exact: true })).toHaveCount(0);
  await page.getByRole('checkbox', { name: 'Allow private saved files for this read', exact: true }).check();
  const saved = await action('Read saved states', `/api/fine-tuning/gpt2/runs/${run.id}/saved`);
  expect(saved.states.map((state: { step: number }) => state.step)).toEqual([0, 1, 2, 3]);
  await page.getByRole('combobox', { name: 'Saved state to compare', exact: true }).selectOption('3');
  await page.getByRole('textbox', { name: 'Fixed prompt', exact: true }).fill('A quiet harbour café\n');
  const result = await job('Compare saved states', 'compare', 'Allow private sources for this comparison');
  readOnly = true;
  const region = page.getByRole('region', { name: 'Saved GPT-2 comparison', exact: true });
  await expect(region).toBeVisible();
  expect(result.revision).toBe(saved.states[3].revision);
  await expect(region).toContainText(`Exact prompt IDs: ${result.prompt_ids.join(', ')}`);
  const losses = region.getByRole('table', { name: 'Same held-back text, two saved states', exact: true });
  await expect(losses.getByRole('row').filter({ has: page.getByRole('rowheader', { name: 'Step 0', exact: true }) }).getByRole('cell').first()).toHaveText(String(result.zero_mean_loss));
  await expect(losses.getByRole('row').filter({ has: page.getByRole('rowheader', { name: 'Step 3', exact: true }) }).getByRole('cell').first()).toHaveText(String(result.final_mean_loss));
  for (const width of [1440, 390]) for (const theme of ['Light', 'Dark']) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole('button', { name: theme, exact: true }).press('Enter');
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: info.outputPath(`gpt2-before-check-${width}-${theme}.png`), fullPage: true });
    const overflow = await page.evaluate(() => [...document.querySelectorAll('*')].map(element => {
      const rect = element.getBoundingClientRect(); const style = getComputedStyle(element);
      return { tag: element.tagName, className: element.className, left: rect.left, right: rect.right,
        width: rect.width, scrollWidth: element.scrollWidth, overflowX: style.overflowX,
        minWidth: style.minWidth, text: element.textContent?.slice(0, 100) };
    }).filter(value => value.right > innerWidth || value.left < 0));
    writeFileSync(info.outputPath(`overflow-${width}-${theme}.json`), JSON.stringify(overflow, null, 2));
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`gpt2-real-${width}-${theme}.png`), fullPage: true });
  }
  writeFileSync(info.outputPath('actual-gpt2-browser-evidence.json'), JSON.stringify({ run, prepared, saved, comparison: result }, null, 2));
  expect(errors).toEqual([]); expect(outward).toEqual([]); expect(passiveWrites).toEqual([]);
});
