import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { renderWithApp } from '../../test/render';
import { fakeFetch, type Routes } from '../../test/fakes';
import { requireAccess } from '../../api/accessSession';
import { expectEveryControlExplained } from '../../test/explained';
import { expectGlossaryAtFirstUseSoon } from '../../test/glossaryFirstUse';
import { qwenContractFixtures as f } from './qwenTypes';
import { QwenOwnTraining } from './QwenOwnTraining';
import type { TrainingInfo, TrainingStatus } from './qwenExamplesApi';

const root = '/api/fine-tuning/qwen';
const id = '12345678-1234-4234-8234-123456789abc';
const off: TrainingStatus = { switch: false, available: false, reasons: [{ code: 'switch_off', message: 'Preparation is off.' }], runs: [] };
const on: TrainingStatus = { ...off, switch: true, available: true, reasons: [] };
const sha = (c: string) => c.repeat(64);
// Test data only, not a measurement.
const update = (step: number) => ({ step, loss: 1 / step, gradient_norm_before_clip: 0.5, target_tokens: 6, seconds: 0.5 });
const running: TrainingInfo = { operation_id: id, state: 'running', job_state: 'running', progress: [update(1), update(2)], stop_requested: false, failure: null, run: null, reopened: null };
const saves = Object.fromEntries(['0', '1', '4', '8', '12'].map(s => [s, { sha256: sha('b'), bytes: 1000 }]));
const done: TrainingInfo = {
  ...running, state: 'completed', job_state: 'completed', progress: Array.from({ length: 12 }, (_, i) => update(i + 1)),
  run: { preparation_id: 'prep', stopped: false, planned_updates: 12, train_rows: 2, frozen_parameters_digest: sha('c'), adapter_digest: sha('d'),
    updates: Array.from({ length: 12 }, (_, i) => ({ ...update(i + 1), row_id: i % 2 ? 'cafe-name' : 'tea-steep', input_tokens: 40, sha256: sha('e') })),
    saves, base: { file: 'model.safetensors', expected_sha256: sha('a'), before_sha256: sha('a'), after_sha256: sha('a') } },
  reopened: Object.fromEntries(['0', '1', '4', '8', '12'].map(s => [s, { ok: true, step: Number(s), adapter_tensors: 112, adapter_elements: 1146880, optimiser_tensors: s === '0' ? 0 : 336, bytes: 1000, sha256: sha('b') }])),
};
const examples = { ...f.ExamplesInfo, effective_private: true };

function setup(routes: Routes) {
  const fetch = fakeFetch(routes);
  renderWithApp(<QwenOwnTraining preparationId="prep" examples={examples} />);
  return fetch;
}
beforeEach(() => { vi.restoreAllMocks(); requireAccess(false); });

it('says why training is unavailable and starts nothing', async () => {
  const fetch = setup({ [`${root}/training`]: { body: off } });
  expect(screen.getByText('Checking whether training is available…')).toBeVisible();
  expect(await screen.findByText('Training is not available in this lab.')).toBeVisible();
  expect(screen.getByText('Preparation is off.')).toBeVisible();
  expect(fetch.mock.calls.filter(([, i]) => i?.method === 'POST')).toHaveLength(0);
});

it('shows an error with a retry when the status cannot be read', async () => {
  setup({ [`${root}/training`]: { status: 409, body: { error: { code: 'qwen_training_store_damaged', message: 'A saved training run could not be read as written.', hint: null } } } });
  expect(await screen.findByText('A saved training run could not be read as written.')).toBeVisible();
  expect(screen.getAllByRole('button', { name: /try again/i }).length).toBeGreaterThan(0);
});

it('needs consent for a private file, trains, and shows losses, the base hashes and each save read again', async () => {
  vi.spyOn(crypto, 'randomUUID').mockReturnValue(id);
  let reads = 0;
  const fetch = setup({
    [`${root}/training`]: { body: on },
    [`POST ${root}/training`]: { status: 202, body: { operation_id: id, state: 'queued' } },
    [`${root}/training/${id}`]: () => ({ body: ++reads < 2 ? running : done }),
  });
  const start = await screen.findByRole('button', { name: 'Start short training' });
  expect(start).toBeDisabled();
  await userEvent.click(screen.getByRole('checkbox', { name: 'Allow private files for this training' }));
  await userEvent.click(start);
  const heading = await screen.findByRole('heading', { name: 'Saved run: 12 of 12 updates' }, { timeout: 3000 });
  await waitFor(() => expect(heading).toHaveFocus());
  const body = JSON.parse(String(fetch.mock.calls.find(([u, i]) => u === `${root}/training` && i?.method === 'POST')![1]!.body));
  expect(body).toEqual({ preparation_id: 'prep', examples_id: examples.examples_id, examples_revision: examples.revision, confirm_private: true, operation_id: id });
  expect(screen.getByText(/both equal the verified copy’s recorded hash/)).toBeVisible();
  expect(screen.getAllByText(/Yes: 112 adapter tensors/)).toHaveLength(5);
  expect(screen.getByRole('checkbox', { name: 'Allow private files for this training' })).not.toBeChecked();
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon(document.body);
});

it('stops after the current update when asked', async () => {
  vi.spyOn(crypto, 'randomUUID').mockReturnValue(id);
  let stopped = false;
  const stoppedRun: TrainingInfo = { ...done, run: { ...done.run!, stopped: true, updates: done.run!.updates.slice(0, 2) } };
  setup({
    [`${root}/training`]: { body: { ...on } },
    [`POST ${root}/training`]: { status: 202, body: { operation_id: id, state: 'queued' } },
    [`${root}/training/${id}`]: () => ({ body: stopped ? stoppedRun : running }),
    [`POST ${root}/training/${id}/stop`]: () => { stopped = true; return { body: { ...running, stop_requested: true } }; },
  });
  await userEvent.click(await screen.findByRole('checkbox', { name: 'Allow private files for this training' }));
  await userEvent.click(screen.getByRole('button', { name: 'Start short training' }));
  await userEvent.click(await screen.findByRole('button', { name: 'Stop training' }));
  expect(await screen.findByRole('heading', { name: 'Saved run: 2 of 12 updates (stopped)' }, { timeout: 3000 })).toBeVisible();
});

it('says before Stop how many completed updates are in no save and would be lost', async () => {
  vi.spyOn(crypto, 'randomUUID').mockReturnValue(id);
  setup({
    [`${root}/training`]: { body: on },
    [`POST ${root}/training`]: { status: 202, body: { operation_id: id, state: 'queued' } },
    [`${root}/training/${id}`]: { body: { ...running, progress: [update(1), update(2), update(3)] } },
  });
  await userEvent.click(await screen.findByRole('checkbox', { name: 'Allow private files for this training' }));
  await userEvent.click(screen.getByRole('button', { name: 'Start short training' }));
  expect(await screen.findByText('Update 3 is done. Stopping now keeps the saves up to the one after update 1; Stop does not save the update reached, so 2 completed updates are not in any save and would be lost. An update under way finishes first, and is saved only if it is update 1, 4, 8 or 12.')).toBeVisible();
  expect(screen.getByRole('button', { name: 'Stop training' })).toBeEnabled();
});

it('before the first update, says that Stop keeps only step 0 and names no update as done', async () => {
  vi.spyOn(crypto, 'randomUUID').mockReturnValue(id);
  setup({
    [`${root}/training`]: { body: on },
    [`POST ${root}/training`]: { status: 202, body: { operation_id: id, state: 'queued' } },
    [`${root}/training/${id}`]: { body: { ...running, progress: [] } },
  });
  await userEvent.click(await screen.findByRole('checkbox', { name: 'Allow private files for this training' }));
  await userEvent.click(screen.getByRole('button', { name: 'Start short training' }));
  expect(await screen.findByText('No update is done yet. Stopping now keeps the save of step 0 (before any update). An update under way finishes first, and is saved only if it is update 1, 4, 8 or 12.')).toBeVisible();
  expect(screen.queryByText(/Update 0 is done/)).toBeNull();
});
