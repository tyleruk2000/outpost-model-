import { useLayoutEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router';
import { ControlHelp, useExplained } from '../../components/ControlHelp';
import { ErrorState, Loading } from '../../components/StateViews';
import { TableScroll } from '../../components/TableScroll';
import { GlossaryTerm } from '../../components/GlossaryTerm';
import { guideHref } from '../../content/guideSlugs';
import type { ExamplesInfo } from './qwenTypes';
import { type TrainingInfo, qwenExamplesApi } from './qwenExamplesApi';
import { waitForPoll } from './gpt2Api';
import { QwenOwnComparison } from './QwenOwnComparison';
import { ChatTuningExport } from '../tuning/ChatTuningExport';
import { shortId } from "../../components/recordNames";

const glossary = (slug: string, text: string) => <Link to={guideHref('docs/glossary.md', slug)}>{text}</Link>;
const STATES: Record<string, string> = {
  queued: 'Waiting for the shared model slot.', running: 'Training.', retained: 'Ending: the lab is still confirming the training process has stopped.',
  failed: 'Failed. No run was saved as completed.', stopped: 'Stopped before training began. No run was saved.',
  unconfirmed: 'A run record exists but no confirmed completed ending names it, so it is not shown as saved.',
  completed: 'Saved.',
};
const short = (sha: string) => `${shortId(sha, "digest")}…`;

/** Step 5 of the own-examples screen: a short adapter training on a completed preparation. */
export function QwenOwnTraining({ preparationId, examples }: { preparationId: string; examples: ExamplesInfo }) {
  const status = useQuery({ queryKey: ['qwen-training'], queryFn: ({ signal }) => qwenExamplesApi.trainingStatus(signal), staleTime: 0 });
  const [consent, setConsent] = useState(false), [busy, setBusy] = useState(false);
  const [job, setJob] = useState<TrainingInfo>(), [error, setError] = useState<unknown>();
  const result = useRef<HTMLHeadingElement>(null);
  const help = { train: useExplained('fineTuning.qwen.train', 'action'), stop: useExplained('fineTuning.qwen.stop_training', 'action') };
  const consentHelp = useExplained('fineTuning.qwen.train_private');
  const needsPrivate = examples.effective_private;
  useLayoutEffect(() => { if (job?.state === 'completed') result.current?.focus(); }, [job?.state]);

  async function train() {
    if (busy || (needsPrivate && !consent)) return;
    setBusy(true); setConsent(false); setError(undefined); setJob(undefined);
    try {
      const operationId = crypto.randomUUID();
      await qwenExamplesApi.train({ preparation_id: preparationId, examples_id: examples.examples_id, examples_revision: examples.revision, confirm_private: needsPrivate, operation_id: operationId });
      const controller = new AbortController();
      let current = await qwenExamplesApi.training(operationId);
      while (current.state === 'queued' || current.state === 'running' || current.job_state === 'running') {
        setJob(current); await waitForPoll(controller.signal); current = await qwenExamplesApi.training(operationId);
      }
      setJob(current); void status.refetch();
    } catch (e) { setError(e); } finally { setBusy(false); }
  }
  async function stop() {
    if (!job) return;
    try { setJob(await qwenExamplesApi.stopTraining(job.operation_id)); } catch (e) { setError(e); }
  }

  const run = job?.run;
  return <section className="qwen-stack" aria-labelledby="qwen-train">
    <h2 id="qwen-train">5. Train a small adapter on these examples</h2>
    <p>
      Training uses the chat lesson’s recipe unchanged: a {glossary('lora-low-rank-adaptation', 'LoRA adapter')} of rank 8 (alpha 16, no dropout)
      on every layer’s query and value matrices, 1,146,880 trainable numbers in 32-bit floats on the <GlossaryTerm term="CPU" />, the base model frozen;{' '}
      {glossary('adamw', 'AdamW')} at learning rate 0.0002 with weight decay 0.01 and no schedule, the <GlossaryTerm term="Gradient norm">gradient norm</GlossaryTerm> clipped to 1.0, seed 0, one row per update. It makes 12 updates, cycling through your training
      rows in file order, and saves the adapter after updates 0, 1, 4, 8 and 12. Each update’s {glossary('loss', 'loss')} is the mean over the
      answer <GlossaryTerm term="Token">tokens</GlossaryTerm> only. It runs as one more sandboxed process that reads a copy of the verified weights; the lab hashes its own copy before and after.
    </p>
    {status.isPending ? <Loading label="Checking whether training is available" /> : status.isError ? <ErrorState error={status.error} retry={() => void status.refetch()} /> : !status.data.available ? <div role="status">
      <p><strong>Training is not available in this lab.</strong></p>
      <ul>{status.data.reasons.map(r => <li key={r.code}>{r.message}</li>)}</ul>
    </div> : <>
      {needsPrivate && <><label className="choice"><input type="checkbox" checked={consent} disabled={busy} aria-describedby={consentHelp.help.describedId} onChange={e => setConsent(e.target.checked)} data-explain="fineTuning.qwen.train_private" />Allow private files for this training</label><ControlHelp {...consentHelp.help} /></>}
      <button type="button" className="button button--primary" {...help.train.control} data-action="fineTuning.qwen.train" disabled={busy || (needsPrivate && !consent)} onClick={() => void train()}>Start short training</button>
      <ControlHelp {...help.train.help} />
    </>}
    {job && <p role="status">{STATES[job.state] ?? job.state}{job.stop_requested && job.state === 'running' ? ' Stopping after the current update.' : ''}{job.failure ? ` ${job.failure.message}` : ''}</p>}
    {busy && job && job.state === 'running' && !job.stop_requested && <StopLoss done={job.progress.length ? Math.max(...job.progress.map(u => u.step)) : 0} />}
    {busy && job && (job.state === 'queued' || job.state === 'running') && !job.stop_requested && <><button type="button" className="button" {...help.stop.control} data-action="fineTuning.qwen.stop_training" onClick={() => void stop()}>Stop training</button><ControlHelp {...help.stop.help} /></>}
    {busy && <Loading label="Training" />}
    {error !== undefined && <ErrorState error={error} />}
    {job && job.progress.length > 0 && !run && <TableScroll label="Updates so far"><table className="data-table"><caption>Updates so far</caption>
      <thead><tr><th scope="col">Update</th><th scope="col">Loss</th><th scope="col">Gradient norm before clipping</th><th scope="col">Seconds</th></tr></thead>
      <tbody>{job.progress.map(u => <tr key={u.step}><td>{u.step}</td><td>{u.loss.toFixed(4)}</td><td>{u.gradient_norm_before_clip.toFixed(3)}</td><td>{u.seconds.toFixed(2)}</td></tr>)}</tbody>
    </table></TableScroll>}
    {run && <div className="qwen-stack">
      <h3 ref={result} tabIndex={-1}>Saved run: {run.updates.length} of {run.planned_updates} updates{run.stopped ? ' (stopped)' : ''}</h3>
      <TableScroll label="Each update"><table className="data-table"><caption>Each update</caption>
        <thead><tr><th scope="col">Update</th><th scope="col">Row</th><th scope="col">Answer tokens</th><th scope="col">Loss</th><th scope="col">Gradient norm before clipping</th></tr></thead>
        <tbody>{run.updates.map(u => <tr key={u.step}><td>{u.step}</td><td>{u.row_id}</td><td>{u.target_tokens}</td><td>{u.loss.toFixed(4)}</td><td>{u.gradient_norm_before_clip.toFixed(3)}</td></tr>)}</tbody>
      </table></TableScroll>
      <p>
        Base model file (<code>{run.base.file}</code>): SHA-256 {short(run.base.before_sha256)} before and {short(run.base.after_sha256)} after;{' '}
        {run.base.before_sha256 === run.base.after_sha256 && run.base.after_sha256 === run.base.expected_sha256 ? 'both equal the verified copy’s recorded hash, so the base did not change.' : 'they differ from the recorded hash.'}
      </p>
      <TableScroll label="Saved adapters"><table className="data-table"><caption>Saved adapters, each read again from its bytes alone</caption>
        <thead><tr><th scope="col">After update</th><th scope="col">Bytes</th><th scope="col">SHA-256</th><th scope="col">Read again</th></tr></thead>
        <tbody>{Object.entries(run.saves).sort((a, b) => Number(a[0]) - Number(b[0])).map(([step, save]) => {
          const again = job?.reopened?.[step];
          return <tr key={step}><td>{step}</td><td>{save.bytes.toLocaleString('en-GB')}</td><td>{short(save.sha256)}</td>
            <td>{again?.ok ? `Yes: ${again.adapter_tensors} adapter tensors, ${again.adapter_elements?.toLocaleString('en-GB')} numbers${again.optimiser_tensors ? `, ${again.optimiser_tensors} optimiser tensors` : ''}` : 'No: the file did not match its record'}</td></tr>;
        })}</tbody>
      </table></TableScroll>
      <p>“Read again” checks the file’s header, the run identity it names and its <GlossaryTerm term="Tensor">tensor</GlossaryTerm> list; it does not run the model. Step 6 below runs it on your held-back rows, and the export below turns the last save into a GGUF file.</p>
    </div>}
    {run && job && job.state === 'completed' && <>
      <QwenOwnComparison runId={job.operation_id} examples={examples} />
      <ChatTuningExport runId={job.operation_id} step={Math.max(...Object.keys(run.saves).map(Number))} source="own" />
    </>}
  </section>;
}

/**
 * What Stop keeps and loses, said before Stop is pressed. server/modellab/fine_tuning/qwen_process.py
 * `_train`: step 0 is saved before update 1; after updates 1, 4, 8 and 12 the save is made before
 * the stop request is next read; Stop is read before each update, so an update under way finishes
 * first, and Stop itself saves nothing.
 */
function StopLoss({ done }: { done: number }) {
  const latest = Math.max(...[0, 1, 4, 8, 12].filter(step => step <= done));
  const lost = done - latest;
  if (done === 0) return <p>No update is done yet. Stopping now keeps the save of step 0 (before any update). An update under way finishes first, and is saved only if it is update 1, 4, 8 or 12.</p>;
  return <p>Update {done} is done. Stopping now keeps the saves up to the one after {latest === 0 ? 'step 0 (before any update)' : `update ${latest}`}; Stop does not save the update reached, so {lost === 0 ? 'no completed update is lost' : `${lost === 1 ? '1 completed update is' : `${lost} completed updates are`} not in any save and would be lost`}. An update under way finishes first, and is saved only if it is update 1, 4, 8 or 12.</p>;
}
