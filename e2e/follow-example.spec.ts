import { expect, test } from "@playwright/test";
import { randomBytes } from "node:crypto";

test("one verified example stays connected through captured arithmetic and inference", async ({ page, request }) => {
  const created = await request.post('/api/tiny-laboratory/runs', { data: { request_id: randomBytes(16).toString('hex'), horizon: 3 } });
  expect(created.ok()).toBeTruthy();
  const id = (await created.json()).id;
  await expect.poll(async () => (await (await request.get(`/api/tiny-laboratory/runs/${id}`)).json()).status).toBe('stopped');
  const failures: string[] = []; page.on('pageerror', error => failures.push(error.message));
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto('/learn');
  await page.getByRole('link', { name: 'Follow one real example through the model' }).click();
  await page.getByRole('combobox', { name: 'Training run', exact: true }).selectOption(id);
  const example = page.getByRole('combobox', { name: 'Example', exact: true });
  await expect(example).toHaveValue('stream_window');
  await example.selectOption('next_batch');
  await page.getByRole('button', { name: 'Follow this example' }).click();
  await expect(page.getByRole('heading', { name: 'Start with writing', exact: true })).toBeVisible();
  await page.getByRole('button', { name: '5. Make questions and answers', exact: true }).click();
  await page.getByRole('button', { name: 'Prediction at position 3', exact: true }).click();
  await expect(page.getByRole('combobox', { name: 'Prediction position', exact: true })).toHaveValue('2');
  await page.getByRole('button', { name: '10. Mix and transform information', exact: true }).click();
  await page.getByRole('button', { name: 'Capture one isolated update' }).click();
  await expect(page.getByRole('heading', { name: 'Follow one attention connection' })).toBeVisible();
  await page.getByRole('combobox', { name: 'Position to compare with' }).selectOption('1');
  await page.getByText("Exact attention arithmetic", {exact:true}).click();
  await expect(page.getByRole("table", { name: "Query-key products", exact:true })).toBeVisible();
  if (process.env.MODELLAB_SCREENSHOTS_DIR) {
    await page.addStyleTag({ content: ".machine-name, .shell__data-dir { visibility: hidden !important; } .shell__header { position: static !important; }" });
    await page.getByRole("region", {name:"Actual attention and neuron arithmetic"}).screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/follow-example-light.png` });
    await page.getByRole('button', { name: 'Dark', exact: true }).click();
    await page.getByRole("region", {name:"Actual attention and neuron arithmetic"}).screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/follow-example-dark.png` });
  }
  await page.getByText('Choose a layer, attention head and weight to capture', { exact: true }).click();
  await page.getByRole('button', { name: 'Read saved weight names' }).click();
  await expect(page.getByRole('combobox', { name: 'Weight tensor', exact: true })).toBeVisible();
  await page.getByLabel('First weight column', { exact: true }).fill('2');
  await page.route('**/api/model-debugger/start', route => route.fulfill({ status: 409, contentType: 'application/json',
    body: JSON.stringify({ error: { code: 'debugger_busy', message: 'A replacement cannot start yet.' } }) }));
  await page.getByRole('button', { name: 'Replace recording with selected probe' }).click();
  await expect(page.getByText('A replacement cannot start yet.')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Follow one attention connection' })).toBeVisible();
  await expect(page.locator('p').filter({ has: page.getByText('Displayed recording:', { exact: true }) })).toContainText('column 0');
  await page.unroute('**/api/model-debugger/start');
  await page.getByRole('button', { name: '15. Make an AdamW update', exact: true }).click();
  await expect(page.getByText(/AdamW uses|optimiser/i).first()).toBeVisible();
  await page.getByRole('button', { name: '18. Generate with saved weights', exact: true }).click();
  await page.getByRole('button', { name: 'Generate three pieces' }).click();
  await page.getByText('Exact generation decisions', {exact:true}).click();
  await expect(page.getByRole('table', { name: 'Actual greedy decisions from the named saved model' })).toBeVisible();
  const detail = await (await request.get(`/api/tiny-laboratory/runs/${id}`)).json();
  expect(detail.step).toBe(0); // The isolated capture and inference never advance the saved run.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  for (const theme of ['Light', 'Dark']) {
    await page.getByRole('button', {name:theme, exact:true}).click();
    const stages = page.getByRole('navigation', {name:'Follow the data stages'}).getByRole('button');
    for (let stage = 0; stage < 18; stage++) {
      await stages.nth(stage).click();
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
    }
  }
  await page.getByRole('button', { name: 'Clear lesson' }).focus(); await page.keyboard.press('Enter');
  await expect(page.getByRole('button', { name: 'Follow this example' })).toBeVisible();
  expect(failures).toEqual([]);
});
