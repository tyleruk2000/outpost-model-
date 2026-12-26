import { type ChangeEvent, type ReactNode, useId, useLayoutEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router';
import { ControlHelp, Explained, useExplained } from '../../components/ControlHelp';
import { Page } from '../../components/Page';
import { Empty, ErrorState, Loading } from '../../components/StateViews';
import { TableScroll } from '../../components/TableScroll';
import { guideHref } from '../../content/guideSlugs';
import { useAccessRequired } from '../../api/accessSession';
import type { ExamplesInfo } from './qwenTypes';
import { type CheckResult, type PreparedPage, type PreparedRow, type PreparationInfo, type TemplateRow, describe, qwenExamplesApi } from './qwenExamplesApi';
import { waitForPoll } from './gpt2Api';
import { QwenOwnTraining } from './QwenOwnTraining';
import './qwenExamples.css';

const glossary = (slug: string, text: string) => <Link to={guideHref('docs/glossary.md', slug)}>{text}</Link>;
const GUIDE = guideHref('docs/own-qwen-examples.md');

/** A worked example in the exact format: three splits, families kept apart. */
export const WORKED_EXAMPLE = [
  { id: 'tea-steep', family: 'tea', split: 'train', system: 'Answer from the passage only.', passages: [{ marker: '1', text: 'Green tea is steeped for two to three minutes.' }], question: 'How long is green tea steeped?', reference: 'Two to three minutes.' },
  { id: 'river-length', family: 'river', split: 'validation', system: 'Answer from the passage only.', passages: [{ marker: '1', text: 'The river is forty kilometres long.' }], question: 'How long is the river?', reference: 'Forty kilometres.' },
  { id: 'bell-count', family: 'bell', split: 'final', system: 'Answer from the passage only.', passages: [{ marker: '1', text: 'The tower holds eight bells.' }], question: 'How many bells are in the tower?', reference: 'Eight.' },
].map(row => JSON.stringify(row)).join('\n');

const SPLITS = ['train', 'validation', 'final'] as const;
const SPLIT_WORDS: Record<(typeof SPLITS)[number], string> = {
  train: 'train: the rows training learns from',
  validation: 'validation: held back to check progress',
  final: 'final: held back for one last check',
};
const OMISSIONS: Record<string, string> = {
  positions_exceed_128: 'Too long: with the template it becomes more than 128 tokens, the most this recipe uses.',
  reserved_content: 'The tokeniser found a control marker inside your text.',
  reference_whitespace: 'The reference answer starts or ends with spaces.',
  template_mismatch: 'The tokeniser’s own template did not give the expected text.',
  token_boundary: 'A token crosses the line between the prompt and the answer, so the answer cannot be labelled exactly.',
  end_marker_boundary: 'The end marker was not a token of its own.',
  token_byte_reconstruction: 'The token bytes did not join back into the template text.',
  row_byte_limit: 'The prepared row was larger than its limit.',
};
const PREPARATION_STATES: Record<string, string> = {
  queued: 'Queued: about to take the shared training slot. If another job holds it, the preparation fails and says so.', running: 'Running the tokeniser in two sandboxed processes.',
  retained: 'Finished, but the lab could not yet confirm every process and file was closed. It keeps everything and tries again.',
  failed: 'Failed. Nothing was published as prepared.', stopped: 'Stopped. Nothing was published as prepared.',
  unconfirmed: 'A prepared record exists but no confirmed completed ending names it, so it is not shown as prepared.',
  completed: 'Completed, and the lab confirmed the saved record matches the finished job’s record.',
};

/** Text of one token's bytes; bytes that are part of a longer character are shown as hex. */
export function tokenText(hex: string): string {
  const bytes = new Uint8Array(hex.match(/../g)!.map(h => parseInt(h, 16)));
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes).replace(/\n/g, '\\n').replace(/ /g, '·');
  } catch {
    return '⟨' + hex.match(/../g)!.join(' ') + '⟩';
  }
}

function TemplateText({ row, label }: { row: TemplateRow; label: string }) {
  return <figure className="qwen-template">
    <pre aria-label={label}>{row.pieces.map((piece, i) => <span key={i} className={`qwen-piece qwen-piece--${piece.kind}${i >= row.prompt_end ? ' qwen-piece--answer' : ''}`}>{piece.text}</span>)}</pre>
    <figcaption>Grey: text the template adds. Blue: your system line, passages and question (the prompt the model reads). Green: your reference answer and the end marker (what it learns to write).</figcaption>
  </figure>;
}

function SplitPicture({ rows }: { rows: { family: string; split: (typeof SPLITS)[number] }[] }) {
  const families = SPLITS.map(split => [...new Set(rows.filter(r => r.split === split).map(r => r.family))]);
  const counts = SPLITS.map(split => rows.filter(r => r.split === split).length);
  const total = Math.max(1, rows.length);
  let x = 0;
  const summary = SPLITS.map((split, i) => `${split}: ${counts[i]!} rows in ${families[i]!.length} families`).join('; ');
  return <div className="qwen-stack">
    <svg className="qwen-bar" viewBox="0 0 100 8" preserveAspectRatio="none" role="img" aria-label={`Rows per split. ${summary}.`}>
      {SPLITS.map((split, i) => { const width = (counts[i]! / total) * 100; const rect = <rect key={split} x={x} y={0} width={width} height={8} className={`qwen-bar--${split}`} />; x += width; return rect; })}
    </svg>
    <ul className="qwen-splits">{SPLITS.map((split, i) => <li key={split}><strong>{SPLIT_WORDS[split]}</strong>: {counts[i]!} rows; families {families[i]!.join(', ') || 'none'}</li>)}</ul>
  </div>;
}

function LabelStrip({ row }: { row: PreparedRow }) {
  const tokens = row.tokens!;
  const trained = tokens.filter(t => t.label !== -100).length;
  return <svg className="qwen-strip" viewBox={`0 0 ${tokens.length} 4`} preserveAspectRatio="none" role="img"
    aria-label={`${tokens.length} tokens. ${trained} have a label (the answer and its end marker); ${tokens.length - trained} are ignored with −100.`}>
    {tokens.map((t, i) => <rect key={i} x={i} y={0} width={0.9} height={4} className={t.label === -100 ? 'qwen-strip--ignored' : 'qwen-strip--trained'} />)}
  </svg>;
}

function PreparedDetail({ row }: { row: PreparedRow }) {
  if (!row.tokens) return <p role="status">Left out: {OMISSIONS[row.reason ?? ''] ?? row.reason}</p>;
  const tokens = row.tokens, start = row.assistant_start!, end = row.assistant_end!;
  return <div className="qwen-stack">
    <LabelStrip row={row} />
    <p>
      This row became {tokens.length} tokens. Positions 0 to {start - 1} are the prompt; their labels are −100, which the
      training loss ignores ({glossary('answer-only-labels-loss-mask', 'answer-only labels')}). The labels at positions {start} to {end - 1}{' '}
      are the token IDs themselves: the answer, ending with token {tokens[end - 1]!.id} (<code>{'<|im_end|>'}</code>).
    </p>
    <p>
      The one shift happens in the loss, not in these labels: position <i>t</i> is scored on the label at <i>t</i> + 1. So
      position {start - 1} (<code>{tokenText(tokens[start - 1]!.bytes)}</code>, the last prompt token) is trained to predict
      token {tokens[start]!.id} (<code>{tokenText(tokens[start]!.bytes)}</code>), and position {end - 2} to predict the end
      marker. {end - start} predictions are trained; no prompt token is ever a target.
    </p>
    <TableScroll label={`Tokens of ${row.id}`}>
      <table className="data-table qwen-table">
        <caption>Token IDs and labels for {row.id}. In the token text, · is a space and \n a new line.</caption>
        <thead><tr><th scope="col" className="data-table__num">Position</th><th scope="col">Token text</th><th scope="col" className="data-table__num">Token ID</th><th scope="col" className="data-table__num">Label</th><th scope="col" className="data-table__num">Trained to predict next</th></tr></thead>
        <tbody>{tokens.map((t, i) => {
          const next = i + 1 < tokens.length ? tokens[i + 1]!.label : -100;
          return <tr key={i} className={next !== -100 ? 'qwen-row--trained' : undefined}><td className="data-table__num">{i}</td><td><code>{tokenText(t.bytes)}</code></td><td className="data-table__num">{t.id}</td><td className="data-table__num">{t.label}</td><td className="data-table__num">{next === -100 ? '—' : next}</td></tr>;
        })}</tbody>
      </table>
    </TableScroll>
  </div>;
}

export function QwenOwnExamples({ navigation }: { navigation?: ReactNode } = {}) {
  const locked = useAccessRequired();
  const client = useQueryClient();
  const saved = useQuery({ queryKey: ['qwen-examples'], queryFn: ({ signal }) => qwenExamplesApi.list(signal), staleTime: 0, enabled: !locked });
  const status = useQuery({ queryKey: ['qwen-preparation'], queryFn: ({ signal }) => qwenExamplesApi.status(signal), staleTime: 0, enabled: !locked });
  const [text, setText] = useState(''), [checked, setChecked] = useState<CheckResult>(), [checkError, setCheckError] = useState<unknown>();
  const [checkRow, setCheckRow] = useState(0), [busy, setBusy] = useState<string>();
  const [name, setName] = useState('My chat examples'), [reviewed, setReviewed] = useState(false), [keepPrivate, setKeepPrivate] = useState(true);
  const [consent, setConsent] = useState<Record<string, boolean>>({});
  const [saveError, setSaveError] = useState<unknown>(), [savedInfo, setSavedInfo] = useState<ExamplesInfo>();
  const [selectedId, setSelectedId] = useState(''), [rows, setRows] = useState<TemplateRow[]>(), [readError, setReadError] = useState<unknown>();
  const [job, setJob] = useState<PreparationInfo>(), [prepareError, setPrepareError] = useState<unknown>();
  const [prepared, setPrepared] = useState<PreparedPage>(), [preparedRow, setPreparedRow] = useState(0);
  const checkHeading = useRef<HTMLHeadingElement>(null), preparedHeading = useRef<HTMLHeadingElement>(null), rowsHeading = useRef<HTMLHeadingElement>(null);
  const active = useRef(false);
  const textId = useId();
  const selected = saved.data?.find(e => e.examples_id === selectedId);
  const needsPrivate = !!selected?.effective_private;

  useLayoutEffect(() => { if (checked) checkHeading.current?.focus(); }, [checked]);
  useLayoutEffect(() => { if (prepared) preparedHeading.current?.focus(); }, [prepared]);
  useLayoutEffect(() => { if (rows) rowsHeading.current?.focus(); }, [rows]);

  const help = {
    example: useExplained('fineTuning.qwen.worked_example', 'action'), check: useExplained('fineTuning.qwen.check', 'action'),
    save: useExplained('fineTuning.qwen.save', 'action'), show: useExplained('fineTuning.qwen.show_rows', 'action'),
    prepare: useExplained('fineTuning.qwen.prepare', 'action'), stop: useExplained('fineTuning.qwen.stop', 'action'),
    prepared: useExplained('fineTuning.qwen.show_prepared', 'action'),
  };
  const consentHelp = {
    save: useExplained('fineTuning.qwen.save_private'), show: useExplained('fineTuning.qwen.show_private'),
    prepare: useExplained('fineTuning.qwen.prepare_private'), prepared: useExplained('fineTuning.qwen.prepared_private'),
  };

  async function run<T>(key: string, work: () => Promise<T>, onError: (e: unknown) => void): Promise<T | undefined> {
    if (active.current) return undefined;
    active.current = true; setBusy(key); setConsent({});
    try { return await work(); } catch (e) { onError(e); return undefined; } finally { active.current = false; setBusy(undefined); }
  }
  const body = () => new Blob([text], { type: 'application/x-ndjson' });

  async function check() {
    setCheckError(undefined); setChecked(undefined);
    const result = await run('check', () => qwenExamplesApi.check(body()), setCheckError);
    if (result) { setCheckRow(0); setChecked(result); }
  }
  async function save() {
    const confirm = keepPrivate && !!consent.save;
    if (!checked?.ok || !reviewed || (keepPrivate && !confirm)) return;
    setSaveError(undefined);
    const info = await run('save', () => qwenExamplesApi.save(body(), { display_name: name.trim(), reviewed: true, private: keepPrivate, confirm_private: confirm, operation_id: crypto.randomUUID() }), setSaveError);
    if (info) { setSavedInfo(info); setSelectedId(info.examples_id); setRows(undefined); setPrepared(undefined); await client.invalidateQueries({ queryKey: ['qwen-examples'] }); }
  }
  async function showRows() {
    if (!selected || (needsPrivate && !consent.show)) return;
    setReadError(undefined);
    const page = await run('show', () => qwenExamplesApi.template(selected.examples_id, { expected_revision: selected.revision, confirm_private: needsPrivate, operation_id: crypto.randomUUID(), limit: 16 }), setReadError);
    if (page) setRows(page.rows);
  }
  async function prepare() {
    if (!selected || (needsPrivate && !consent.prepare)) return;
    setPrepareError(undefined); setPrepared(undefined); setJob(undefined);
    await run('prepare', async () => {
      const operationId = crypto.randomUUID();
      await qwenExamplesApi.start({ examples_id: selected.examples_id, examples_revision: selected.revision, confirm_private: needsPrivate, operation_id: operationId });
      const controller = new AbortController();
      setJob({ operation_id: operationId, state: 'queued', job_state: 'queued', preparation_revision: null });
      let current = await qwenExamplesApi.preparation(operationId);
      while (current.state === 'queued' || current.state === 'running' || current.job_state === 'running') {
        setJob(current); await waitForPoll(controller.signal); current = await qwenExamplesApi.preparation(operationId);
      }
      setJob(current); await client.invalidateQueries({ queryKey: ['qwen-preparation'] });
    }, setPrepareError);
  }
  async function stop() {
    if (!job) return;
    try { setJob(await qwenExamplesApi.stop(job.operation_id)); } catch (e) { setPrepareError(e); }
  }
  async function showPrepared() {
    if (!selected || job?.state !== 'completed' || (needsPrivate && !consent.prepared)) return;
    setPrepareError(undefined);
    const page = await run('prepared', async () => {
      // Every page is read with current access; the rows arrive a few at a time.
      let offset: number | null = 0, first: PreparedPage | undefined; const all: PreparedRow[] = [];
      while (offset !== null) {
        const next = await qwenExamplesApi.rows(job.operation_id, { examples_id: selected.examples_id, expected_revision: selected.revision, confirm_private: needsPrivate, operation_id: crypto.randomUUID(), offset });
        first ??= next; all.push(...next.rows); offset = next.next_offset;
      }
      return { ...first!, rows: all, next_offset: null };
    }, setPrepareError);
    if (page) { setPreparedRow(0); setPrepared(page); }
  }
  async function readFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    if (file.size > 1048576) { setCheckError(new Error('The file is larger than 1 MiB.')); return; }
    setText(await file.text()); setChecked(undefined);
  }

  // Each checkbox writes its registry id literally at the call site, so the controls inventory sees it.
  const box = (key: keyof typeof consentHelp) => ({ type: 'checkbox' as const, checked: !!consent[key], disabled: !!busy,
    'aria-describedby': consentHelp[key].help.describedId, onChange: (e: ChangeEvent<HTMLInputElement>) => setConsent(v => ({ ...v, [key]: e.target.checked })) });
  const checkedRow = checked?.rows[checkRow];
  const status_ = status.data;

  return <Page title="Prepare your own chat examples for Qwen" lede="Write question-and-answer examples, check them, and see exactly how each one becomes the token IDs and labels a fine-tune would train on.">
    {navigation}
    <div className="gpt2-fine-tuning qwen-examples">
      <p>
        A <strong>chat example</strong> here is one question with the passage it is about and the answer you want, the reference.
        A {glossary('chat-template', 'chat template')} wraps the rows in fixed marker text so {glossary('qwen-qwen3-06b', 'Qwen3-0.6B')} can
        tell who is speaking. The {glossary('tokeniser-tokeniser_id', 'tokeniser')} turns that text into {glossary('token-id-id', 'token IDs')}.
        Training then scores only the answer: every prompt token gets the label −100, which the loss ignores. This page shows each step with your rows.
      </p>
      <ol className="gpt2-flow"><li>Write or upload examples</li><li>Check every line</li><li>Save them, private by default</li><li>Prepare with the real tokeniser</li><li>Train a small adapter</li></ol>
      <p>Nothing here downloads anything. Only step 5 trains: a small adapter, never the base model’s own weights. <Link to={GUIDE}>Read the guide to own Qwen examples</Link>.</p>
      {locked ? <Empty title="Access required" hint="Unlock the lab before reading or saving examples." /> : <>

      <section className="qwen-stack" aria-labelledby="qwen-write">
        <h2 id="qwen-write">1. Write or upload examples</h2>
        <p>One JSON object per line ({glossary('json-lines-jsonl', 'JSON Lines')}), with <code>id</code>, <code>family</code>, <code>split</code>, <code>system</code>, <code>passages</code> (one or two, marked 1 and 2), <code>question</code> and <code>reference</code>. Rows that come from the same source share a family; a family stays in one split (a {glossary('source-family', 'source family')}).</p>
        {/* Labelled by its own element, not by wrapping: a wrapping label would add the typed text to the box's name. */}
        <Explained id="fineTuning.qwen.text">{control => <div className="field"><label className="field__label" htmlFor={textId}>Examples (JSON Lines)</label><textarea id={textId} className="field__input" {...control} rows={8} spellCheck={false} value={text} onChange={e => { setText(e.target.value); setChecked(undefined); }} /></div>}</Explained>
        <Explained id="fineTuning.qwen.file">{control => <label className="field"><span className="field__label">Examples file</span><input className="field__input" {...control} type="file" accept=".jsonl,.ndjson,application/x-ndjson,text/plain" onChange={e => void readFile(e)} /></label>}</Explained>
        <div className="qwen-actions">
          <button type="button" className="button" {...help.example.control} data-action="fineTuning.qwen.worked_example" disabled={!!busy} onClick={() => { setText(WORKED_EXAMPLE); setChecked(undefined); }}>Use the worked example</button>
          <button type="button" className="button button--primary" {...help.check.control} data-action="fineTuning.qwen.check" disabled={!!busy || !text.trim()} onClick={() => void check()}>Check examples</button>
        </div>
        <ControlHelp {...help.example.help} /><ControlHelp {...help.check.help} />
        {busy === 'check' && <Loading label="Checking every line" />}
        {checkError !== undefined && <ErrorState error={checkError} />}
        {checked && <div className="qwen-stack">
          <h3 ref={checkHeading} tabIndex={-1}>{checked.ok ? `All ${checked.rows.length} rows can be saved` : `${checked.problems.length} ${checked.problems.length === 1 ? 'problem' : 'problems'} to fix`}</h3>
          {checked.problems.length > 0 && <TableScroll label="Refused lines"><table className="data-table qwen-table">
            <caption>Refused lines and why</caption>
            <thead><tr><th scope="col">Line</th><th scope="col">Field</th><th scope="col">Why</th></tr></thead>
            <tbody>{checked.problems.map((p, i) => <tr key={i}><td>{p.line || 'whole file'}</td><td>{p.field || '—'}</td><td>{describe(p.code)}{p.marker ? ` Marker: ${p.marker}` : ''}{p.other_line ? ` (first seen on line ${p.other_line}${p.other_split ? `, in ${p.other_split}` : ''})` : ''}</td></tr>)}</tbody>
          </table></TableScroll>}
          {checked.warnings.includes('training_rows_exceed_recipe') && <p role="status">More than 12 training rows: this can be saved, but the fixed recipe trains on at most 12, so preparation refuses it.</p>}
          {checked.rows.length > 0 && <>
            {!checked.ok && <p>The picture below counts only the lines that passed.</p>}
            <SplitPicture rows={checked.rows} />
            <Explained id="fineTuning.qwen.check_row">{control => <label className="field"><span className="field__label">Row to show</span><select className="field__input" {...control} value={checkRow} onChange={e => setCheckRow(Number(e.target.value))}>{checked.rows.map((r, i) => <option key={r.id} value={i}>{`Line ${r.line}: ${r.id} (${r.split})`}</option>)}</select></label>}</Explained>
            {checkedRow && <TemplateText row={checkedRow} label={`Template text for ${checkedRow.id}`} />}
            <p>How many tokens a row becomes is measured only by the real tokeniser, in step 4. Rows over 128 tokens are left out there, with the reason.</p>
          </>}
        </div>}
      </section>

      <section className="qwen-stack" aria-labelledby="qwen-save">
        <h2 id="qwen-save">2. Save them</h2>
        <Explained id="fineTuning.qwen.name">{control => <label className="field"><span className="field__label">Name</span><input className="field__input" {...control} maxLength={80} value={name} onChange={e => setName(e.target.value)} /></label>}</Explained>
        <Explained id="fineTuning.qwen.reviewed">{control => <label className="choice"><input type="checkbox" {...control} checked={reviewed} onChange={e => setReviewed(e.target.checked)} />I have reviewed every reference answer</label>}</Explained>
        <Explained id="fineTuning.qwen.private">{control => <label className="choice"><input type="checkbox" {...control} checked={keepPrivate} onChange={e => setKeepPrivate(e.target.checked)} />Keep these examples private</label>}</Explained>
        {keepPrivate && <><label className="choice"><input {...box('save')} data-explain="fineTuning.qwen.save_private" />Allow private files for this save</label><ControlHelp {...consentHelp.save.help} /></>}
        <button type="button" className="button" {...help.save.control} data-action="fineTuning.qwen.save" disabled={!!busy || !checked?.ok || !reviewed || !name.trim() || (keepPrivate && !consent.save)} onClick={() => void save()}>Save examples</button>
        <ControlHelp {...help.save.help} />
        {!checked?.ok && <p>Check the examples first; only a file with no problems can be saved.</p>}
        {busy === 'save' && <Loading label="Saving examples" />}
        {saveError !== undefined && <ErrorState error={saveError} />}
        {savedInfo && <p role="status">Saved {savedInfo.total} rows as “{savedInfo.display_name}”.</p>}
      </section>

      <section className="qwen-stack" aria-labelledby="qwen-saved">
        <h2 id="qwen-saved">3. Saved examples</h2>
        {saved.isPending ? <Loading label="Loading saved examples" /> : saved.isError ? <ErrorState error={saved.error} retry={() => void saved.refetch()} /> : !saved.data.length ? <Empty title="No saved examples yet" hint="Check and save a file above." /> : <>
          <Explained id="fineTuning.qwen.saved">{control => <label className="field"><span className="field__label">Saved examples</span><select className="field__input" {...control} value={selectedId} onChange={e => { setSelectedId(e.target.value); setRows(undefined); setPrepared(undefined); setJob(undefined); }}><option value="">Choose saved examples</option>{saved.data.map(e => <option key={e.examples_id} value={e.examples_id}>{`${e.display_name} · ${e.total} rows${e.effective_private ? ' · private' : ''}`}</option>)}</select></label>}</Explained>
          {selected && <>
            <p>{selected.counts.train} train, {selected.counts.validation} validation and {selected.counts.final} final rows. {selected.effective_private ? 'Private: every read asks again.' : 'Not private.'} The lab cannot tell whether Qwen saw these texts while it was first trained, and family labels are yours, so they do not prove rows are independent.</p>
            {needsPrivate && <><label className="choice"><input {...box('show')} data-explain="fineTuning.qwen.show_private" />Allow private files for this reading</label><ControlHelp {...consentHelp.show.help} /></>}
            <button type="button" className="button" {...help.show.control} data-action="fineTuning.qwen.show_rows" disabled={!!busy || (needsPrivate && !consent.show)} onClick={() => void showRows()}>Show saved rows</button>
            <ControlHelp {...help.show.help} />
            {busy === 'show' && <Loading label="Reading saved rows" />}
            {readError !== undefined && <ErrorState error={readError} />}
            {rows && <div className="qwen-stack"><h3 ref={rowsHeading} tabIndex={-1}>{rows.length < selected.total ? `Template text of the first ${rows.length} of ${selected.total} saved rows` : rows.length === 1 ? 'Template text of 1 saved row' : `Template text of ${rows.length} saved rows`}</h3>{rows.map(r => <TemplateText key={r.id} row={r} label={`Template text for ${r.id} (${r.split})`} />)}</div>}
          </>}
        </>}
      </section>

      <section className="qwen-stack" aria-labelledby="qwen-prepare">
        <h2 id="qwen-prepare">4. Prepare with the real tokeniser</h2>
        <p>Preparation runs Qwen’s own tokeniser twice, in two separate processes inside the macOS {glossary('sandbox-sandbox-exec', 'sandbox')}: one sees only the training rows, the other only the held-back rows. It reads the tokeniser files only, never the model weights.</p>
        {status.isPending ? <Loading label="Checking whether preparation is available" /> : status.isError ? <ErrorState error={status.error} retry={() => void status.refetch()} /> : !status_!.available ? <div className="qwen-stack" role="status">
          <p><strong>Preparation is not available in this lab.</strong></p>
          <ul>{status_!.reasons.map(r => <li key={r.code}>{r.message}</li>)}</ul>
          <p><Link to={guideHref('docs/own-qwen-examples.md', 'turn-preparation-on')}>How the owner turns preparation on</Link></p>
        </div> : !selected ? <p>Choose saved examples above first.</p> : <>
          {needsPrivate && <><label className="choice"><input {...box('prepare')} data-explain="fineTuning.qwen.prepare_private" />Allow private files for this preparation</label><ControlHelp {...consentHelp.prepare.help} /></>}
          <button type="button" className="button button--primary" {...help.prepare.control} data-action="fineTuning.qwen.prepare" disabled={!!busy || (needsPrivate && !consent.prepare)} onClick={() => void prepare()}>Prepare examples</button>
          <ControlHelp {...help.prepare.help} />
        </>}
        {job && <p role="status">{PREPARATION_STATES[job.state] ?? job.state}{job.failure ? ` ${job.failure.message}` : ''}</p>}
        {busy === 'prepare' && job && (job.state === 'queued' || job.state === 'running') && <><button type="button" className="button" {...help.stop.control} data-action="fineTuning.qwen.stop" onClick={() => void stop()}>Stop preparation</button><ControlHelp {...help.stop.help} /></>}
        {busy === 'prepare' && <Loading label="Preparing" />}
        {prepareError !== undefined && <ErrorState error={prepareError} />}
        {job?.state === 'completed' && selected && <>
          {needsPrivate && <><label className="choice"><input {...box('prepared')} data-explain="fineTuning.qwen.prepared_private" />Allow private files for these prepared rows</label><ControlHelp {...consentHelp.prepared.help} /></>}
          <button type="button" className="button" {...help.prepared.control} data-action="fineTuning.qwen.show_prepared" disabled={!!busy || (needsPrivate && !consent.prepared)} onClick={() => void showPrepared()}>Show prepared rows</button>
          <ControlHelp {...help.prepared.help} />
        </>}
        {prepared && <div className="qwen-stack">
          <h3 ref={preparedHeading} tabIndex={-1}>Prepared: {prepared.admitted_counts.train + prepared.admitted_counts.validation + prepared.admitted_counts.final} of {prepared.total} rows</h3>
          {Object.entries(prepared.omitted).map(([reason, count]) => <p role="status" key={reason}>{count} left out. {OMISSIONS[reason] ?? reason}</p>)}
          <p>The fixed recipe makes 12 training steps, one row each, cycling through the training rows: {prepared.planned_row_ids.join(', ')}. {prepared.data_eligible ? 'Every row was admitted.' : 'Because a row was left out, these examples cannot start training: edit the file and save it again.'}</p>
          <Explained id="fineTuning.qwen.prepared_row">{control => <label className="field"><span className="field__label">Prepared row</span><select className="field__input" {...control} value={preparedRow} onChange={e => setPreparedRow(Number(e.target.value))}>{prepared.rows.map((r, i) => <option key={r.id} value={i}>{`${r.id} (${r.split})${r.tokens ? '' : ' · left out'}`}</option>)}</select></label>}</Explained>
          {prepared.rows[preparedRow] && <><TemplateText row={prepared.rows[preparedRow]!} label={`Template text for ${prepared.rows[preparedRow]!.id}`} /><PreparedDetail row={prepared.rows[preparedRow]!} /></>}
        </div>}
      </section>
      {job?.state === 'completed' && selected && <QwenOwnTraining key={job.operation_id} preparationId={job.operation_id} examples={selected} />}
      </>}
    </div>
  </Page>;
}
