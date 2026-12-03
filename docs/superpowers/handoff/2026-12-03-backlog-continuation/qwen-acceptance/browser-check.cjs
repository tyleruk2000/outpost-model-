const fs = require('fs');
const assert = require('node:assert/strict');
const { chromium, expect: baseExpect } = require('/Users/tylerallen/Documents/projects/outpost-model-/e2e/node_modules/@playwright/test');
const expect = baseExpect.configure({ timeout: 15000 });
const root = process.argv[2] || '/private/tmp/modellab-qwen-root-gate2';
const server = JSON.parse(fs.readFileSync(root + '/server.json', 'utf8'));
const base = `http://127.0.0.1:${server.port}`;
const run = fs.readdirSync(server.data_dir + '/runs').filter(name => /^[a-f0-9]{12}$/.test(name));
assert.equal(run.length, 1);
const id = run[0];
async function get(path) {
  const response = await fetch(base + path);
  assert.equal(response.status, 200, path);
  return response.json();
}
(async () => {
  assert.equal(JSON.parse(fs.readFileSync(root + '/guide-result.json', 'utf8')).return_code, 0);
  const meta = await get(`/api/chat-tuning/runs/${id}`);
  assert.equal(meta.comparison_status, 'complete');
  assert.deepEqual(meta.saved_steps, [0, 1, 4, 8, 12]);
  const step = await get(`/api/chat-tuning/runs/${id}/steps/1?revision=${meta.revision}`);
  const comparison = await get(`/api/chat-tuning/runs/${id}/comparison`);
  assert.equal(comparison.status, 'available');
  const target = step.targets[0];
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const writes = [], outward = [], errors = [];
  page.on('response', response => { if (response.url().includes('/api/chat-tuning/')) console.log('Response', response.status(), response.url()); });
  page.on('pageerror', error => errors.push(String(error)));
  await page.route('**/*', route => {
    const request = route.request();
    if (new URL(request.url()).origin !== base) { outward.push(request.url()); return route.abort(); }
    if (!['GET', 'HEAD'].includes(request.method())) { writes.push(request.method() + ' ' + request.url()); return route.abort(); }
    return route.continue();
  });
  try {
    await page.goto(`${base}/train/chat-tuning?run=${id}&step=1&mode=inspect&position=${target.target_position}`);
    const saved = page.getByRole('region', { name: 'Saved step evidence', exact: true });
    await expect(saved.getByRole('heading', { name: 'Saved step 1', exact: true })).toBeVisible();
    await expect(saved).toContainText(`token ID ${step.row.input_ids[target.target_position]}`);
    await expect(saved).toContainText(`Measured target probability: ${target.probability}; negative log probability: ${target.nll}.`);
    const operands = saved.getByRole('table', { name: 'Measured update operands' });
    for (const [name, key] of [['Weight before', 'before'], ['Raw gradient', 'raw_gradient'], ['Weight after', 'after'], ['Target probability before', 'probability_before'], ['Target probability after', 'probability_after']]) {
      const row = operands.getByRole('row').filter({ has: page.getByRole('rowheader', { name, exact: true }) });
      await expect(row.getByRole('cell')).toHaveText(String(step.checkpoint.capture[key]));
    }
    for (const item of comparison.result.cases) {
      await page.getByRole('combobox', { name: 'Held-back case', exact: true }).selectOption(item.id);
      for (const [title, arm] of [['Original base', item.base], ['Base with saved adapter', item.tuned]]) {
        const region = page.getByRole('region', { name: title, exact: true });
        await expect(region).toContainText('Reply status: ' + arm.status);
        if (arm.reply !== null) await expect.poll(() => region.locator('blockquote').textContent()).toBe(arm.reply);
      }
    }
    const cases = [];
    for (const width of [1440, 390]) for (const theme of ['Light', 'Dark']) for (const mode of ['Learn', 'Explore', 'Inspect']) {
      await page.setViewportSize({ width, height: 1000 });
      await page.getByRole('button', { name: theme, exact: true }).press('Enter');
      await page.getByRole('navigation', { name: 'Lesson depth' }).getByRole('link', { name: mode, exact: true }).press('Enter');
      await expect(page.getByRole('combobox', { name: 'Saved step', exact: true })).toHaveValue('1');
      await expect(page.getByRole('heading', { name: 'Saved step 1', exact: true })).toBeVisible();
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      await page.screenshot({ path: `${root}/saved-${width}-${theme}-${mode}.png`, fullPage: true });
      cases.push({ width, theme, mode });
    }
    await page.goto(`${base}/train/chat-tuning?run=${id}&step=2&mode=inspect`);
    await expect(page.getByText('The selected step is unavailable. Choose a saved step explicitly.')).toBeVisible();
    await expect(page.getByRole('region', { name: 'Saved step evidence', exact: true })).toHaveCount(0);
    await page.goto(`${base}/guides/chat-model-fine-tuning`);
    await expect(page.getByRole('heading', { name: 'Follow a chat model through a small update', exact: true })).toBeVisible();
    assert.deepEqual(writes, []); assert.deepEqual(outward, []); assert.deepEqual(errors, []);
    fs.writeFileSync(root + '/browser-proof.json', JSON.stringify({run_id:id, checkpoint_revision:step.checkpoint.checkpoint_revision, comparison_revision:comparison.result.receipt_revision, cases, replies_checked:comparison.result.cases.length, writes, outward, errors}, null, 2));
    console.log('Passed 12 real saved-evidence layouts, exact targets/operands, six reply pairs, missing-step and guide checks');
  } catch (error) { fs.writeFileSync(root + '/browser-error-text.txt', await page.locator('body').innerText()); await page.screenshot({path:root + '/browser-error.png',fullPage:true}); throw error; } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
