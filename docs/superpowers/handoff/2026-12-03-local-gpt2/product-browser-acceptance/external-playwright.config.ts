import { defineConfig, devices } from '/Users/tylerallen/Documents/projects/outpost-model-/e2e/node_modules/@playwright/test/index.mjs';

const baseURL = process.env.MODELLAB_GPT2_ACCEPTANCE_BASE_URL;
if (!baseURL) throw new Error('MODELLAB_GPT2_ACCEPTANCE_BASE_URL must identify the existing disposable listener');
const url = new URL(baseURL);
if (url.protocol !== 'http:' || url.hostname !== '127.0.0.1' || !url.port || url.username || url.password || url.pathname !== '/' || url.search || url.hash)
  throw new Error('Use an explicit http://127.0.0.1:<port> disposable listener origin');

export default defineConfig({
  testDir: '/Users/tylerallen/Documents/projects/outpost-model-/e2e',
  testMatch: 'gpt2-acceptance.spec.ts',
  outputDir: '/private/tmp/gpt2-browser-acceptance-results',
  workers: 1,
  fullyParallel: false,
  retries: 0,
  forbidOnly: true,
  timeout: 1_800_000,
  expect: { timeout: 15_000 },
  reporter: 'list',
  use: { baseURL: url.origin, headless: true, trace: 'off', serviceWorkers: 'block' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  // Intentionally no webServer, build hook or disposable-data bootstrap.
});
