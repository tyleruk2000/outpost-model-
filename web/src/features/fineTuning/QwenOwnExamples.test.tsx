import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { renderWithApp } from '../../test/render';
import { fakeFetch, type Routes } from '../../test/fakes';
import { requireAccess } from '../../api/accessSession';
import { expectEveryControlExplained } from '../../test/explained';
import { qwenContractFixtures as f } from './qwenTypes';
import { QwenOwnExamples, WORKED_EXAMPLE, tokenText } from './QwenOwnExamples';
import type { CheckResult, PreparedPage, PreparationStatus, TemplateRow } from './qwenExamplesApi';

const root = '/api/fine-tuning/qwen';
const template: TemplateRow = {
  id: 'tea-steep', family: 'tea', split: 'train', prompt_end: 7,
  pieces: [
    { text: '<|im_start|>system\n', kind: 'wrapper', marker: null }, { text: 'Answer.', kind: 'system', marker: null },
    { text: '<|im_end|>\n<|im_start|>user\n', kind: 'wrapper', marker: null }, { text: '[1] ', kind: 'wrapper', marker: null },
    { text: 'Tea.', kind: 'passage', marker: '1' }, { text: '\n', kind: 'wrapper', marker: null },
    { text: 'How long?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', kind: 'wrapper', marker: null },
    { text: 'Two.', kind: 'reference', marker: null }, { text: '<|im_end|>', kind: 'end_marker', marker: null }, { text: '\n', kind: 'wrapper', marker: null },
  ],
};
const ok: CheckResult = { ok: true, problems: [], counts: { train: 1, validation: 1, final: 1 }, warnings: [],
  rows: [{ ...template, line: 1 }, { ...template, id: 'river-length', family: 'river', split: 'validation', line: 2 }, { ...template, id: 'bell-count', family: 'bell', split: 'final', line: 3 }] };
const off: PreparationStatus = { switch: false, available: false, reasons: [{ code: 'switch_off', message: 'Preparation is off.' }], preparations: [], active: [], maximum_preview_rows: 8 };
const on: PreparationStatus = { ...off, switch: true, available: true, reasons: [] };
const info = { ...f.ExamplesInfo, display_name: 'Private examples' };
const hex = (text: string) => Array.from(new TextEncoder().encode(text), b => b.toString(16).padStart(2, '0')).join('');
// Test data only: four tokens, the last two are the answer and its end marker.
const page: PreparedPage = {
  operation_id: 'op', preparation_revision: 'a'.repeat(64), total: 2, offset: 0, next_offset: null,
  admitted_counts: { train: 1, validation: 0, final: 0 }, data_eligible: false, omitted: { positions_exceed_128: 1 },
  train_order: ['tea-steep'], planned_row_ids: Array(12).fill('tea-steep'),
  rows: [
    { ...template, reason: null, assistant_start: 2, assistant_end: 4, tokens: [
      { id: 10, label: -100, piece: 'a', bytes: hex('Tea') }, { id: 11, label: -100, piece: 'b', bytes: hex('\n') },
      { id: 12, label: 12, piece: 'c', bytes: hex('Two.') }, { id: 151645, label: 151645, piece: 'd', bytes: hex('<|im_end|>') }] },
    { ...template, id: 'long-notes', reason: 'positions_exceed_128' },
  ],
};

function setup(extra: Routes = {}) {
  const fetch = fakeFetch({ [`${root}/examples`]: { body: [] }, [`${root}/preparation`]: { body: off }, ...extra });
  renderWithApp(<QwenOwnExamples />);
  return fetch;
}
beforeEach(() => { vi.restoreAllMocks(); requireAccess(false); });

it('loads passively, then shows the empty list and why preparation is unavailable', async () => {
  const fetch = setup();
  expect(screen.getByText('Loading saved examples…')).toBeVisible();
  expect(await screen.findByText('No saved examples yet')).toBeVisible();
  expect(await screen.findByText('Preparation is off.')).toBeVisible();
  expect(screen.getByText('Preparation is not available in this lab.')).toBeVisible();
  // Step 5 trains an adapter, so the page must not say nothing here trains a model.
  expect(screen.queryByText(/Nothing here trains a model/)).toBeNull();
  expect(screen.getByText(/Nothing here downloads anything\. Only step 5 trains: a small adapter, never the base model’s own weights\./)).toBeVisible();
  expect(fetch.mock.calls.filter(([, i]) => i?.method === 'POST')).toHaveLength(0);
  expectEveryControlExplained();
});

it('shows an error with a retry when the list cannot be read', async () => {
  setup({ [`${root}/examples`]: { status: 409, body: { code: 'owned_examples_unavailable' } } });
  expect(await screen.findByText('The saved examples could not be read as they were written. Nothing was changed.')).toBeVisible();
  expect(screen.getAllByRole('button', { name: 'Try again' }).length).toBeGreaterThan(0);
});

it('checks every line, lists each refusal in plain words and focuses the result', async () => {
  const refused: CheckResult = { ok: false, rows: [], counts: null, warnings: [], problems: [
    { line: 2, code: 'control_marker', field: 'system', marker: '<|' },
    { line: 4, code: 'family_split_leak', field: 'family', other_line: 1, other_split: 'train' }] };
  const fetch = setup({ [`POST ${root}/examples/check`]: { body: refused } });
  const u = userEvent.setup();
  await u.click(await screen.findByRole('button', { name: 'Use the worked example' }));
  expect(screen.getByLabelText('Examples (JSON Lines)')).toHaveValue(WORKED_EXAMPLE);
  await u.click(screen.getByRole('button', { name: 'Check examples' }));
  const heading = await screen.findByRole('heading', { name: '2 problems to fix' });
  expect(heading).toHaveFocus();
  const table = screen.getByRole('table', { name: 'Refused lines and why' });
  expect(within(table).getByText(/control marker the chat template uses itself/)).toBeVisible();
  expect(within(table).getByText(/first seen on line 1, in train/)).toBeVisible();
  const sent = fetch.mock.calls.find(([url]) => url === `${root}/examples/check`)!;
  expect(await (sent[1]!.body as Blob).text()).toBe(WORKED_EXAMPLE);
  expect(screen.getByRole('button', { name: 'Save examples' })).toBeDisabled();
});

it('a clean check draws the split picture and template text; a private save needs its own permission', async () => {
  const fetch = setup({ [`POST ${root}/examples/check`]: { body: ok }, [`POST ${root}/examples`]: { body: info } });
  const u = userEvent.setup();
  await u.type(await screen.findByLabelText('Examples (JSON Lines)'), 'x');
  await u.click(screen.getByRole('button', { name: 'Check examples' }));
  expect(await screen.findByRole('heading', { name: 'All 3 rows can be saved' })).toHaveFocus();
  expect(screen.getByRole('img', { name: /train: 1 rows in 1 families/ })).toBeVisible();
  expect(screen.getByLabelText('Template text for tea-steep')).toHaveTextContent('Two.<|im_end|>');
  const save = screen.getByRole('button', { name: 'Save examples' });
  await u.click(screen.getByLabelText('I have reviewed every reference answer'));
  expect(save).toBeDisabled();
  await u.click(screen.getByLabelText('Allow private files for this save'));
  await u.click(save);
  expect(await screen.findByText('Saved 3 rows as “Private examples”.')).toBeVisible();
  const request = fetch.mock.calls.find(([url, init]) => url === `${root}/examples` && init?.method === 'POST')!;
  const header = JSON.parse(new Headers(request[1]!.headers).get('X-Qwen-Import')!);
  expect(header).toMatchObject({ reviewed: true, private: true, confirm_private: true });
  expectEveryControlExplained();
});

it('prepares only when available, reports completed from the server, and explains the shift with real numbers', async () => {
  let polls = 0;
  setup({
    [`${root}/examples`]: { body: [info] }, [`${root}/preparation`]: { body: on },
    [`POST ${root}/preparation`]: { status: 202, body: { operation_id: 'op', state: 'queued' } },
    [`POST ${root}/preparation/op/rows`]: { body: page },
  });
  // The operation id is made in the page; answer any status poll for it.
  const fetch = vi.mocked(globalThis.fetch);
  const original = fetch.getMockImplementation()!;
  fetch.mockImplementation(async (input, init) => {
    const url = String(input);
    if (url.startsWith(`${root}/preparation/`) && !url.endsWith('/rows') && (init?.method ?? 'GET') === 'GET') {
      polls += 1;
      return new Response(JSON.stringify({ operation_id: 'op', state: polls > 1 ? 'completed' : 'running', job_state: polls > 1 ? 'completed' : 'running', preparation_revision: null }), { status: 200 });
    }
    if (url === `${root}/preparation/${'op'}/rows` || url.endsWith('/rows')) return original(`${root}/preparation/op/rows`, init);
    return original(input, init);
  });
  const u = userEvent.setup();
  await u.selectOptions(await screen.findByLabelText('Saved examples'), info.examples_id);
  const prepare = screen.getByRole('button', { name: 'Prepare examples' });
  expect(prepare).toBeDisabled();
  await u.click(screen.getByLabelText('Allow private files for this preparation'));
  await u.click(prepare);
  expect(await screen.findByText(/Completed, and the lab confirmed/, {}, { timeout: 3000 })).toBeVisible();
  await u.click(screen.getByLabelText('Allow private files for these prepared rows'));
  await u.click(screen.getByRole('button', { name: 'Show prepared rows' }));
  expect(await screen.findByRole('heading', { name: 'Prepared: 1 of 2 rows' })).toHaveFocus();
  expect(screen.getByText(/1 left out\. Too long/)).toBeVisible();
  expect(screen.getByText(/positions 2 to 3 are the token IDs themselves/)).toBeVisible();
  expect(screen.getByText(/position 1 \(.*the last prompt token\) is trained to predict\s+token 12/)).toBeVisible();
  expect(screen.getByRole('img', { name: '4 tokens. 2 have a label (the answer and its end marker); 2 are ignored with −100.' })).toBeVisible();
  expect(screen.getByRole('table', { name: 'Token IDs and labels for tea-steep. In the token text, · is a space and \\n a new line.' })).toBeVisible();
  await u.selectOptions(screen.getByLabelText('Prepared row'), '1');
  expect(screen.getByText(/Left out: Too long/)).toBeVisible();
  expectEveryControlExplained();
  await waitFor(() => expect(polls).toBeGreaterThan(1));
});

it('asks for access before reading anything when the lab is locked', async () => {
  requireAccess(true);
  const fetch = setup();
  expect(await screen.findByText('Access required')).toBeVisible();
  expect(fetch.mock.calls.filter(([url]) => String(url).startsWith(root))).toHaveLength(0);
});

it('shows bytes that are part of a longer character as hex', () => {
  expect(tokenText('e4b8')).toBe('⟨e4 b8⟩');
  expect(tokenText(hex('a b\n'))).toBe('a·b\\n');
});

it('shows saved rows as template text, focuses them and says when only the first rows are shown', async () => {
  const many = { ...info, total: 20 };
  setup({ [`${root}/examples`]: { body: [many] }, [`POST ${root}/examples/${many.examples_id}/template`]: { body: { info: many, offset: 0, rows: [template], next_offset: 1 } } });
  const u = userEvent.setup();
  await u.selectOptions(await screen.findByLabelText('Saved examples'), many.examples_id);
  if (many.effective_private) await u.click(screen.getByLabelText('Allow private files for this reading'));
  await u.click(screen.getByRole('button', { name: 'Show saved rows' }));
  expect(await screen.findByRole('heading', { name: 'Template text of the first 1 of 20 saved rows' })).toHaveFocus();
  expect(screen.getByLabelText('Template text for tea-steep (train)')).toHaveTextContent('Two.<|im_end|>');
});
