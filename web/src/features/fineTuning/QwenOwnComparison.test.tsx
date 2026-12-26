import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { renderWithApp } from '../../test/render';
import { fakeFetch } from '../../test/fakes';
import { requireAccess } from '../../api/accessSession';
import { expectEveryControlExplained } from '../../test/explained';
import { expectGlossaryAtFirstUseSoon } from '../../test/glossaryFirstUse';
import { qwenContractFixtures as f } from './qwenTypes';
import { QwenOwnComparison } from './QwenOwnComparison';
import type { ComparisonCase, ComparisonInfo } from './qwenExamplesApi';

const root = '/api/fine-tuning/qwen';
const run = '12345678-1234-4234-8234-123456789abc';
const sha = (c: string) => c.repeat(64);
// Test data only, not a measurement.
const reply = (id: string, text: string, ids: number[], match: boolean): ComparisonCase => ({
  index: 0, id, split: 'validation', prompt_ids: [1, 2, 3], output_ids: ids, output_text: text, reference_ids: [5], reference_text: 'Forty kilometres.',
  finish: 'end_of_turn', output_tokens: ids.length, literal_match: match, reference_mean_nll: 0.5, reference_positions: 4, seconds: 1.25 });
const summary = { operation_id: run, training_run_id: run, adapter: { step: 12, sha256: sha('b') }, stopped: false,
  base: { file: 'model.safetensors', expected_sha256: sha('a'), before_sha256: sha('a'), after_sha256: sha('a') },
  rows: 2, compared: 2, changed: 1, literal_matches: { base: 0, tuned: 1 }, lower_reference_nll: 2, complete: true, not_attempted: 0, omitted: 0,
  ended: { base: null, tuned: null } };
const done: ComparisonInfo = { operation_id: run, state: 'completed', job_state: 'completed', progress: [], stop_requested: false, failure: null, summary };
const rows = [
  { id: 'river-length', split: 'validation', prompt_ids: [1, 2, 3], reference_text: 'Forty kilometres.', changed: true,
    base: reply('river-length', 'The river is forty kilometres long.', [7, 8], false), tuned: reply('river-length', 'Forty kilometres.', [5], true) },
  { id: 'bell-count', split: 'final', prompt_ids: [1, 2], reference_text: 'Eight.', changed: false,
    base: reply('bell-count', 'Eight bells.', [9], false), tuned: reply('bell-count', 'Eight bells.', [9], false) },
];
const examples = { ...f.ExamplesInfo, effective_private: true };

beforeEach(() => { vi.restoreAllMocks(); requireAccess(false); });

it('compares only after consent and shows both replies side by side with what a few rows cannot show', async () => {
  const user = userEvent.setup();
  vi.spyOn(crypto, 'randomUUID').mockReturnValue(run as `${string}-${string}-${string}-${string}-${string}`);
  const fetch = fakeFetch({ [`POST ${root}/evaluations`]: { body: { operation_id: run, state: 'queued' } },
    [`${root}/evaluations/${run}`]: { body: done }, [`POST ${root}/evaluations/${run}/rows`]: { body: { operation_id: run, rows } } });
  renderWithApp(<QwenOwnComparison runId={run} examples={examples} />);
  const button = screen.getByRole('button', { name: 'Compare on held-back rows' });
  expect(button).toBeDisabled();
  await user.click(screen.getByRole('checkbox', { name: 'Allow private files for this comparison' }));
  await user.click(button);
  expect(await screen.findByRole('heading', { name: /2 of 2 held-back rows answered by both; 1 reply changed/ })).toHaveFocus();
  expect(screen.getByText(/A handful of rows shows what these two models wrote/)).toBeVisible();
  expect(screen.getByText(/An exact token match is not a judgement of meaning/)).toBeVisible();
  const table = await screen.findByRole('table', { name: 'Replies side by side' });
  expect(within(table).getByText('The river is forty kilometres long.')).toBeVisible();
  expect(within(table).getAllByText('Eight bells.')).toHaveLength(2);
  expect(within(table).getAllByRole('row')[1]).toHaveTextContent('Yes');
  expect(within(table).getAllByRole('row')[2]).toHaveTextContent('No');
  const started = JSON.parse(String(fetch.mock.calls.find(([url, init]) => url === `${root}/evaluations` && init?.method === 'POST')![1]!.body));
  expect(started).toMatchObject({ training_run_id: run, confirm_private: true });
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon(document.body);
});

it('shows a refusal plainly and keeps nothing', async () => {
  const user = userEvent.setup();
  fakeFetch({ [`POST ${root}/evaluations`]: { status: 409, body: { error: { code: 'qwen_evaluation_unavailable', message: 'The held-back comparison is not available in this lab.', hint: null } } } });
  renderWithApp(<QwenOwnComparison runId={run} examples={{ ...examples, effective_private: false }} />);
  await user.click(screen.getByRole('button', { name: 'Compare on held-back rows' }));
  expect(await screen.findByText('The held-back comparison is not available in this lab.')).toBeVisible();
  expect(screen.queryByRole('table')).toBeNull();
});
