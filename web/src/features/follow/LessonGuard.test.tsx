import { act, render, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { expect, it, afterEach } from 'vitest';
import { fakeFetch } from '../../test/fakes';
import { LessonGuard } from './LessonGuard';
import { clearLesson, createLesson, readLesson } from './session';
import type { SavedObservation } from '../microscope/modelState';
import type { TargetData } from '../microscope/targets/targetsApi';
afterEach(clearLesson);
it('revokes a retained lesson when its saved step is removed while another page is open', async () => {
  const selection = { runId: 'abcdefabcdef', step: 0, revision: 'a'.repeat(64), confirmPrivate: false };
  const observation = { selection, manifest: { tokeniser: { sha256: 'b'.repeat(64) } }, raw: '{}' } as SavedObservation;
  const targets = { source: { run_id: selection.runId, step: 0, revision: selection.revision },
    tokeniser: { sha256: 'b'.repeat(64) }, rows: [{ inputs: [1] }], dataset: { id: '123456789abc', split_text_match: true } } as TargetData;
  createLesson(observation, targets);
  const run = { id: selection.runId, checkpoints: [0], snapshots: [], config: {} };
  fakeFetch({ '/api/runs?read_only=true': { body: [run] }, '/api/datasets/123456789abc': { body: { private: false } } });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><LessonGuard /></QueryClientProvider>);
  await waitFor(() => expect(client.getQueryState(['runs', 'read-only-catalogue'])?.status).toBe('success'));
  expect(readLesson()).not.toBeNull();
  act(() => client.setQueryData(['runs', 'read-only-catalogue'], [{ ...run, checkpoints: [] }]));
  await waitFor(() => expect(readLesson()).toBeNull());
});
