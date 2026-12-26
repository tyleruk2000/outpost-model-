import { useLayoutEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { ControlHelp, useExplained } from '../../components/ControlHelp';
import { ErrorState, Loading } from '../../components/StateViews';
import { TableScroll } from '../../components/TableScroll';
import { guideHref } from '../../content/guideSlugs';
import type { ExamplesInfo } from './qwenTypes';
import { type ComparisonCase, type ComparisonInfo, type ComparisonRow, qwenExamplesApi } from './qwenExamplesApi';
import { waitForPoll } from './gpt2Api';
import { shortId } from "../../components/recordNames";

const glossary = (slug: string, text: string) => <Link to={guideHref('docs/glossary.md', slug)}>{text}</Link>;
const STATES: Record<string, string> = {
  queued: 'Waiting for the shared model slot.', running: 'Comparing.', retained: 'Ending: the lab is still confirming both processes have stopped.',
  failed: 'Failed. No comparison was saved as completed.', stopped: 'Stopped before the comparison began. Nothing was saved.',
  unconfirmed: 'A comparison record exists but no confirmed completed ending names it, so it is not shown as saved.',
  completed: 'Saved.',
};
const FINISH: Record<string, string> = { end_of_turn: 'ended its turn', end_of_text: 'ended the text', max_new_tokens: 'reached 64 new tokens' };
const short = (sha: string) => `${shortId(sha, "digest")}…`;

/**
 * Step 6 of the own-examples screen: the base alone and the base with this run's last save
 * answer the same held-back rows (server/modellab/fine_tuning/qwen_evaluation.py), shown side
 * by side with which replies changed. Nothing here grades a reply.
 */
export function QwenOwnComparison({ runId, examples }: { runId: string; examples: ExamplesInfo }) {
  const [consent, setConsent] = useState(false), [busy, setBusy] = useState(false);
  const [job, setJob] = useState<ComparisonInfo>(), [rows, setRows] = useState<ComparisonRow[]>(), [error, setError] = useState<unknown>();
  const result = useRef<HTMLHeadingElement>(null);
  const help = { compare: useExplained('fineTuning.qwen.compare', 'action'), stop: useExplained('fineTuning.qwen.stop_compare', 'action') };
  const consentHelp = useExplained('fineTuning.qwen.compare_private');
  const needsPrivate = examples.effective_private;
  useLayoutEffect(() => { if (job?.state === 'completed') result.current?.focus(); }, [job?.state]);

  async function compare() {
    if (busy || (needsPrivate && !consent)) return;
    setBusy(true); setConsent(false); setError(undefined); setJob(undefined); setRows(undefined);
    try {
      const operationId = crypto.randomUUID();
      await qwenExamplesApi.compare({ training_run_id: runId, examples_id: examples.examples_id, examples_revision: examples.revision, confirm_private: needsPrivate, operation_id: operationId });
      const controller = new AbortController();
      let current = await qwenExamplesApi.comparison(operationId);
      while (current.state === 'queued' || current.state === 'running' || current.job_state === 'running') {
        setJob(current); await waitForPoll(controller.signal); current = await qwenExamplesApi.comparison(operationId);
      }
      setJob(current);
      if (current.state === 'completed') {
        const page = await qwenExamplesApi.comparisonRows(operationId, { examples_id: examples.examples_id, expected_revision: examples.revision, confirm_private: needsPrivate, operation_id: crypto.randomUUID() });
        setRows(page.rows);
      }
    } catch (e) { setError(e); } finally { setBusy(false); }
  }
  async function stop() {
    if (!job) return;
    try { setJob(await qwenExamplesApi.stopComparison(job.operation_id)); } catch (e) { setError(e); }
  }

  const summary = job?.summary;
  return <section className="qwen-stack" aria-labelledby="qwen-compare">
    <h2 id="qwen-compare">6. Compare replies on your held-back rows</h2>
    <p>
      The base model alone, then the base with this run’s last saved adapter, answer the same held-back rows (validation and final) in the
      same order. Each starts from the row’s own prompt, with thinking off and the reference answer left out, and decodes {glossary('greedy', 'greedily')}
      for at most 64 new {glossary('token', 'tokens')}. Each runs as its own sandboxed process with a copy of the verified weights, and the lab hashes its own copy
      before and after. For each reply the lab also scores the reference answer by {glossary('teacher-forcing', 'teacher forcing')}: its mean{' '}
      {glossary('cross-entropy', 'cross-entropy')} over the answer tokens and the end-of-turn marker (its {glossary('loss', 'loss')}), lower meaning the model finds the reference more likely.
    </p>
    {busy ? null : <>
      {needsPrivate && <><label className="choice"><input type="checkbox" checked={consent} disabled={busy} aria-describedby={consentHelp.help.describedId} onChange={e => setConsent(e.target.checked)} data-explain="fineTuning.qwen.compare_private" />Allow private files for this comparison</label><ControlHelp {...consentHelp.help} /></>}
      <button type="button" className="button button--primary" {...help.compare.control} data-action="fineTuning.qwen.compare" disabled={needsPrivate && !consent} onClick={() => void compare()}>Compare on held-back rows</button>
      <ControlHelp {...help.compare.help} />
    </>}
    {job && <p role="status">{STATES[job.state] ?? job.state}{job.stop_requested && job.state === 'running' ? ' Stopping after the row under way.' : ''}{job.failure ? ` ${job.failure.message}` : ''}</p>}
    {busy && job && job.state === 'running' && <p>{job.progress.filter(p => p.arm === 'base').length} rows answered by the base, {job.progress.filter(p => p.arm === 'tuned').length} with the adapter.</p>}
    {busy && job && (job.state === 'queued' || job.state === 'running') && !job.stop_requested && <><button type="button" className="button" {...help.stop.control} data-action="fineTuning.qwen.stop_compare" onClick={() => void stop()}>Stop comparing</button><ControlHelp {...help.stop.help} /></>}
    {busy && <Loading label="Comparing" />}
    {error !== undefined && <ErrorState error={error} />}
    {summary && <div className="qwen-stack">
      <h3 ref={result} tabIndex={-1}>{summary.compared} of {summary.rows} held-back rows answered by both; {summary.changed} {summary.changed === 1 ? 'reply' : 'replies'} changed</h3>
      <p>
        Adapter: the save after update {summary.adapter.step} (SHA-256 {short(summary.adapter.sha256)}). The reply is exactly the reference’s tokens in{' '}
        {summary.literal_matches.base} of {summary.compared} rows for the base and {summary.literal_matches.tuned} with the adapter. The adapter gave the
        reference a lower loss than the base in {summary.lower_reference_nll} of {summary.compared}.
        {summary.not_attempted ? ` ${summary.not_attempted} held-back rows were not attempted (the comparison answers at most 125).` : ''}
        {summary.omitted ? ` ${summary.omitted} held-back rows were left out by the preparation and are not compared.` : ''}
        {!summary.complete ? ' Not every row was answered by both, so this is not a complete comparison.' : ''}
      </p>
      <p>
        Base model file (<code>{summary.base.file}</code>): SHA-256 {short(summary.base.before_sha256)} before and {short(summary.base.after_sha256)} after;{' '}
        {summary.base.before_sha256 === summary.base.after_sha256 && summary.base.after_sha256 === summary.base.expected_sha256 ? 'both equal the verified copy’s recorded hash.' : 'they differ from the recorded hash.'}
      </p>
      <p>
        <strong>What these rows can and cannot show.</strong> A handful of rows shows what these two models wrote for these prompts with this decoding,
        nothing more. An exact token match is not a judgement of meaning: a correct reply in other words does not match, and the lab does not grade
        replies. A change on a few rows is not evidence that the adapter generally helps or harms; the base may already have met similar text
        before you wrote these rows, and your rows decide which families are held back.
      </p>
      {rows ? <TableScroll label="Replies side by side"><table className="data-table"><caption>Replies side by side</caption>
        <thead><tr><th scope="col">Row</th><th scope="col">Reference</th><th scope="col">Base alone</th><th scope="col">With the adapter</th><th scope="col">Changed</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.id}>
          <th scope="row">{row.id}<br /><small>{row.split}, prompt {row.prompt_ids?.length ?? 0} tokens</small></th>
          <td>{row.reference_text ?? 'Not answered'}</td>
          <Reply value={row.base} />
          <Reply value={row.tuned} />
          <td>{row.changed === null ? 'Not compared' : row.changed ? 'Yes' : 'No'}</td>
        </tr>)}</tbody>
      </table></TableScroll> : <Loading label="Reading the rows" />}
    </div>}
  </section>;
}

function Reply({ value }: { value: ComparisonCase | null }) {
  if (!value) return <td>Not answered</td>;
  return <td>
    <span className="qwen-reply">{value.output_text || '(empty)'}</span><br />
    <small>{value.output_tokens} tokens, {FINISH[value.finish] ?? value.finish}; {value.literal_match ? 'exactly the reference' : 'not the reference’s exact tokens'}; reference loss {value.reference_mean_nll.toFixed(3)} over {value.reference_positions} tokens; {value.seconds.toFixed(2)} s</small>
  </td>;
}
