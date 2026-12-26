/**
 * The lesson's Qwen arms: the same seven questions asked of the float Qwen3-0.6B base
 * alone, with the best note in its input, and with LoRA adapters trained on the notes.
 * Every number comes from the person's own saved record (server/modellab/learn_lookup/qwen.py).
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount, formatDate, formatLearningRate } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { countNumber } from "../../components/partNumbers";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { SummaryStrip } from "../../components/SummaryStrip";
import { TableScroll } from "../../components/TableScroll";
import { guideHref } from "../../content/guideSlugs";
import { overviewKey, qwenRunQuery, readJob, startQwenRun, stopJob,
  type Job, type Overview, type QwenArmId, type QwenRecord, type QwenRow, type QwenSummary, type Verdict } from "./api";
import { focusIsLost } from "../../components/focusKeeper";
import { shortId } from "../../components/recordNames";

const MAX_SEED = 999;
const VERDICT: Record<Verdict, { mark: string; word: string }> = {
  right: { mark: "✓", word: "right" }, wrong: { mark: "✗", word: "wrong" }, unchecked: { mark: "?", word: "could not check" },
};
const STAGES: Record<string, string> = {
  checking: "Checking that no question is in the notes", opening: "Copying the checked base into the job and opening it",
  asking_base: "Asking the base alone, then with the best note in its input",
  learning: "Training an adapter on snapshot 1’s notes", asking_trained: "Asking with the adapter",
  learning_again: "Training a fresh adapter on snapshot 2’s notes", asking_after: "Asking against snapshot 2",
  closing: "Removing the adapter and checking the base’s fingerprint", saving: "Saving the record",
};
const short = (sha: string) => shortId(sha, "digest");
const ms = (value: number) => value >= 120_000 ? `${Math.floor(value / 60_000)} min ${Math.round((value % 60_000) / 1000)} s`
  : value >= 1000 ? `${(Math.round(value / 100) / 10).toLocaleString("en-GB")} s` : `${formatCount(Math.round(value))} ms`;

export function QwenPanel({ overview }: { overview: Overview }) {
  const q = overview.qwen;
  const client = useQueryClient();
  const [jobId, setJob] = useState(overview.active?.kind === "qwen" ? overview.active.id : "");
  const [chosen, setChosen] = useState("");
  const [startedHere, setStartedHere] = useState("");
  const start = useMutation({ mutationFn: (seed: number) => startQwenRun(seed),
    onSuccess: job => { setJob(job.id); setStartedHere(job.id); client.setQueryData(["learnLookup", "job", job.id], job); } });
  const job = useQuery({
    queryKey: ["learnLookup", "job", jobId], queryFn: () => readJob(jobId), enabled: !!jobId,
    refetchInterval: query => query.state.data && !["running", "stopping"].includes(query.state.data.state) ? false : 1000,
  });
  const stop = useMutation({ mutationFn: stopJob, onSuccess: next => client.setQueryData(["learnLookup", "job", next.id], next) });
  const running = !!job.data && ["running", "stopping"].includes(job.data.state);
  const finished = job.data && !running ? job.data : undefined;
  useEffect(() => {
    if (!finished) return;
    if (finished.run_id) setChosen(finished.run_id);
    void client.invalidateQueries({ queryKey: overviewKey });
  }, [client, finished?.id, finished?.state]); // eslint-disable-line react-hooks/exhaustive-deps
  const shownId = chosen && q.runs.some(run => run.id === chosen) ? chosen : q.runs[0]?.id ?? "";
  const record = useQuery(qwenRunQuery(shownId));
  const nextSeed = q.runs.length ? Math.min(MAX_SEED, Math.max(...q.runs.map(run => run.seed)) + 1) : 0;
  const r = q.recipe;

  return <section className="kb-panel" aria-labelledby="ll-qwen">
    <h2 id="ll-qwen">The same comparison on Qwen3-0.6B</h2>
    <p>The small models above are each trained here, so B, C and D start from a base that knows only the practice text. This part uses
      one real pretrained model, the float Qwen3-0.6B bundle, and the same weights for every arm:</p>
    <ul className="ll-steps">
      <li><strong>B, Qwen alone.</strong> The question in the same layout as above, sent as one user message through the model’s own
        {" "}<GlossaryTerm term="Chat template">chat template</GlossaryTerm>, with thinking off.</li>
      <li><strong>C, Qwen with an adapter trained on the notes.</strong> A <GlossaryTerm term="LoRA">LoRA</GlossaryTerm> adapter is trained on
        the five notes’ text (<GlossaryTerm term="Continued pretraining">continued pretraining</GlossaryTerm>: next-token training, no
        questions and no answers); the base’s weights are frozen. Then the question alone goes in.</li>
      <li><strong>D, Qwen with retrieval.</strong> The base, with the best <GlossaryTerm term="BM25">BM25</GlossaryTerm> note placed in
        its input.</li>
      <li><strong>After the note changes.</strong> C is asked as it is, D searches snapshot 2, and a fresh adapter is trained on snapshot 2.</li>
    </ul>
    <details className="kb-details">
      <summary>Every Qwen setting</summary>
      <dl className="ll-recipe">
        <div><dt>Adapter</dt><dd>LoRA rank {r.r}, alpha {r.lora_alpha}, dropout {r.lora_dropout}, on {r.target_modules.join(" and ")} in every layer</dd></div>
        <div><dt>Adapter training</dt><dd>{formatCount(r.updates)} updates; each reads all five notes once, joined by a blank line, in an order drawn
          from the seed; AdamW at a constant {formatLearningRate(r.learning_rate)}, weight decay {r.weight_decay}, gradient clipped to norm {r.clip_norm};
          32-bit floats on the processor, {r.cpu_threads} threads</dd></div>
        <div><dt>How the recipe was chosen</dt><dd>On separate made-up notes about “Bittern”, with their own questions, never on this lesson’s
          questions: the guide lists the settings tried and what each gave.</dd></div>
        <div><dt>Answers</dt><dd>Greedy (the most likely token each time), thinking off, up to {q.max_new_tokens} tokens or the end of the
          model’s turn; checked with the same rule as above</dd></div>
        <div><dt>Where it runs</dt><dd>One sandboxed child process, the same fence as the chat model lesson’s, on Apple M2 Max with macOS 15.6.1 only
          (the only platform that fence was measured on)</dd></div>
      </dl>
    </details>

    {!q.runnable ? <Steps overview={overview} /> : <>
      <div className="kb-actions">
        <Explained action="learnLookup.qwen.start">
          {control => <button {...control} type="button" className="button button--primary" disabled={running || start.isPending}
            onClick={() => start.mutate(0)}>Run the Qwen arms</button>}
        </Explained>
        {q.runs.length > 0 && <Explained action="learnLookup.qwen.repeat">
          {control => <button {...control} type="button" className="button" disabled={running || start.isPending}
            onClick={() => start.mutate(nextSeed)}>Repeat the Qwen arms with another seed</button>}
        </Explained>}
      </div>
      <p className="section__note">Seed 0 first{q.runs.length > 0 ? `; the repeat uses seed ${nextSeed}` : ""}. The seed draws the adapters’ first
        random weights and the order the notes are read in; the base, notes and questions stay the same.
        {q.runs[0] ? ` Your last Qwen run took ${ms(q.runs[0].wall_ms)}.` : " How long it takes has not been measured on this computer yet."}</p>
    </>}
    {start.isError && <ErrorState error={start.error} />}
    {job.isError && <ErrorState error={job.error} retry={() => void job.refetch()} />}
    {job.data && <LiveJob job={job.data} stages={q.stages} onStop={() => stop.mutate(job.data!.id)} stopping={stop.isPending}
      claimFocus={startedHere === job.data.id} />}
    {stop.isError && <ErrorState error={stop.error} />}

    <h3>Qwen results</h3>
    {!shownId ? <Empty title="No Qwen run yet" hint={q.runnable ? "Press Run the Qwen arms. Nothing is trained until you do."
      : "The steps above say what this lab needs first."} />
      : record.isPending ? <Loading label="Opening the saved Qwen run" />
        : record.isError ? <ErrorState error={record.error} retry={() => void record.refetch()} />
          : <Results record={record.data} overview={overview} />}
    {q.runs.length > 0 && <Spread overview={overview} />}
    {q.runs.length > 1 && <Explained id="learnLookup.qwen.saved.choose">
      {control => <label className="kb-single-field">Saved Qwen run<select {...control} value={shownId}
        onChange={event => setChosen(event.target.value)}>
        {q.runs.map(run => <option key={run.id} value={run.id}>{formatDate(run.created_at)}, seed {run.seed}</option>)}
      </select></label>}
    </Explained>}
    <p className="section__note">The guide records a run of these arms on this kind of computer, across seeds, beside the small models’
      result: <Link to={guideHref("docs/concepts/learn-or-look-up.md")}>Learn or look up guide</Link>.</p>
  </section>;
}

function Steps({ overview }: { overview: Overview }) {
  const q = overview.qwen;
  return <>
    <p><strong>The Qwen arms cannot run here yet.</strong> {q.reason ?? ""}</p>
    <ol className="ll-steps">
      <li>{q.assets === "ready" ? "Done: the bundle is verified in this lab." : <>Bring the bundle in on the <Link to="/train/chat-tuning">chat model
        lesson</Link>: start Model lab with <code>MODELLAB_QWEN3_SOURCE</code> set to the folder holding it and press <em>Use a verified local
        copy</em>, or use that page’s owner-approved <em>Download the training model</em>.
        {q.assets === "invalid" ? " The copy in this lab did not verify, so bring it in again." : ""} <GlossaryTerm term="Revision">Revision</GlossaryTerm> <code>{shortId(q.revision, "revision")}</code>.</>}</li>
      <li>{q.training_tools === "ready" ? "Done: the chat model lesson’s tools are ready." : <>Make the chat model lesson’s tools ready: its
        setup on the <Link to="/train/chat-tuning">chat model lesson</Link> says which part of the optional examples environment is missing.</>}</li>
      <li>Come back here and press <em>Run the Qwen arms</em>. Nothing is downloaded by this page.</li>
    </ol>
  </>;
}

function LiveJob({ job, stages, onStop, stopping, claimFocus }: {
  job: Job; stages: string[]; onStop: () => void; stopping: boolean; claimFocus: boolean;
}) {
  const running = job.state === "running" || job.state === "stopping";
  const stopButton = useRef<HTMLButtonElement>(null);
  const outcome = useRef<HTMLParagraphElement>(null);
  const wasRunning = useRef(running);
  useLayoutEffect(() => {
    if (claimFocus && running) stopButton.current?.focus();
  }, [claimFocus, job.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useLayoutEffect(() => {
    const ended = wasRunning.current && !running;
    wasRunning.current = running;
    const lost = focusIsLost();
    if (ended && (claimFocus || lost)) outcome.current?.focus();
  }, [running]); // eslint-disable-line react-hooks/exhaustive-deps
  const elapsed = Date.now() - Date.parse(job.started_at);
  return <div className="ll-live" role="status" aria-live="polite">
    <p ref={outcome} tabIndex={-1}><strong>{job.state === "running" ? "Running" : job.state === "stopping" ? "Stopping" : job.state === "complete" ? "Finished and saved"
      : job.state === "stopped" ? "Stopped: nothing was saved" : "Failed"}</strong>
      {running && <> · step {countNumber(stages.indexOf(job.stage))} of {stages.length}: {STAGES[job.stage] ?? job.stage}
        {job.total ? ` (question ${formatCount((job.done ?? 0) + 1)} of ${formatCount(job.total)})` : ""}</>}</p>
    {running && Number.isFinite(elapsed) && elapsed >= 0 && <p className="section__note">{ms(elapsed)} so far.</p>}
    {job.error && <ErrorState error={new ApiError({ status: 0, code: job.error.code, message: job.error.message, hint: job.error.hint })} />}
    {running && <Explained action="learnLookup.qwen.stop">
      {control => <button {...control} ref={stopButton} type="button" className="button" aria-disabled={stopping || job.state === "stopping" || undefined}
        onClick={() => { if (!stopping && job.state !== "stopping") onStop(); }}>Stop the Qwen arms</button>}
    </Explained>}
  </div>;
}

const count = (rows: QwenRow[], arm: QwenArmId) => rows.filter(row => row.arm === arm && row.check.verdict === "right").length;

function Results({ record, overview }: { record: QwenRecord; overview: Overview }) {
  const q = overview.qwen;
  const changed = (arm: QwenArmId) => record.after.find(row => row.arm === arm && row.kind === "changed");
  return <>
    <p className="section__note">Saved {formatDate(record.created_at)} · {record.machine.hardware ?? record.machine.machine}, macOS {record.machine.macos},
      {" "}<GlossaryTerm term="CPU">CPU</GlossaryTerm>, {record.machine.torch_threads} threads, seed {record.recipe.seed} · {ms(record.timing.wall_ms)} in
      all. Base fingerprint (SHA-256 of its weights) {short(record.base.sha256_opened)} when opened and {short(record.base.sha256_closed)} at the
      end: {record.base_unchanged ? "unchanged" : "changed, which should not happen"}.</p>
    <SummaryStrip label="Qwen right answers by arm, snapshot 1" items={q.before.map(arm => ({
      label: q.arms[arm].title, value: `${count(record.before, arm)} of ${record.before.filter(row => row.arm === arm).length}`,
      detail: q.arms[arm].notes_in === "adapter" ? "notes in an adapter" : q.arms[arm].notes_in === "input" ? "notes in the input" : "no notes",
    }))} />
    <ul className="ll-notice">
      <li>After the note changed to 5 servers: C (adapter from snapshot 1) wrote “{changed("qwen_trained")?.check.read ?? "—"}”, D wrote
        “{changed("qwen_retrieval")?.check.read ?? "—"}”, and the retrained adapter wrote “{changed("qwen_retrained")?.check.read ?? "—"}”.</li>
    </ul>
    <Table rows={record.before} arms={q.before} overview={overview} part="before" />
    <Table rows={record.after} arms={q.after} overview={overview} part="after" />
    <Costs record={record} overview={overview} />
    <details className="kb-details">
      <summary>Every answer with its exact input</summary>
      <p className="section__note">The input is exactly what the model read, after the chat template; the highlighted part is what it wrote.
        Only the text up to the first line break is checked.</p>
      {[...record.before, ...record.after].map((row, index) => <details key={index} className="kb-details">
        <summary>{q.arms[row.arm].title}, snapshot {row.snapshot}: {overview.questions.find(item => item.id === row.question_id)?.text} {VERDICT[row.check.verdict].mark} {VERDICT[row.check.verdict].word}</summary>
        <p className="section__note">{formatCount(row.answer.input_tokens)} input tokens, {formatCount(row.answer.output_tokens)} output tokens,
          {" "}{ms(row.answer.wall_ms)}; stopped at {row.answer.stopped === "end_of_turn" ? "the end of the model’s turn" : "the token limit"}.
          {row.search ? ` Search: ${row.search.chosen[0]?.name ?? "no note matched"}.` : ""}
          {row.check.reason ? ` Could not check because ${row.check.reason}.` : ""}</p>
        <pre className="ll-text" tabIndex={0} aria-label="The exact input text">{row.answer.rendered_input}<mark className="ll-output">{row.answer.output}</mark></pre>
      </details>)}
    </details>
  </>;
}

function Table({ rows, arms, overview, part }: { rows: QwenRow[]; arms: QwenArmId[]; overview: Overview; part: "before" | "after" }) {
  const caption = part === "before" ? "Qwen answers against snapshot 1" : "Qwen answers against snapshot 2";
  return <TableScroll label={caption}>
    <table className="data-table ll-matrix">
      <caption>{caption}</caption>
      <thead><tr><th scope="col">Question</th>{arms.map(arm => <th key={arm} scope="col">{overview.qwen.arms[arm].title}</th>)}</tr></thead>
      <tbody>{overview.questions.map(item => <tr key={item.id}>
        <th scope="row">{item.text}<span className="ll-expected">Right: {item.expected[part === "before" ? "1" : "2"]}</span></th>
        {arms.map(arm => {
          const row = rows.find(r => r.arm === arm && r.question_id === item.id);
          if (!row) return <td key={arm}>Not asked</td>;
          return <td key={arm} data-verdict={row.check.verdict}>
            <span aria-hidden="true">{VERDICT[row.check.verdict].mark} </span>{VERDICT[row.check.verdict].word}: “{row.check.read || "(nothing)"}”
          </td>;
        })}
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

function Costs({ record, overview }: { record: QwenRecord; overview: Overview }) {
  const q = overview.qwen;
  const mean = (arm: QwenArmId, pick: (row: QwenRow) => number) => {
    const own = [...record.before, ...record.after].filter(row => row.arm === arm);
    return own.length ? own.reduce((sum, row) => sum + pick(row), 0) / own.length : 0;
  };
  const learned = (arm: QwenArmId) => arm === "qwen_trained" ? record.learning.trained : arm === "qwen_retrained" ? record.learning.retrained : null;
  return <>
    <h3>What each Qwen arm cost</h3>
    <TableScroll label="Cost of each Qwen arm">
      <table className="data-table ll-costs">
        <caption>Cost of each Qwen arm, measured in this run</caption>
        <thead><tr><th scope="col">Arm</th><th scope="col" className="data-table__num">Training time</th>
          <th scope="col" className="data-table__num">Adapter size</th><th scope="col" className="data-table__num">Mean input tokens</th>
          <th scope="col" className="data-table__num">Mean output tokens</th><th scope="col" className="data-table__num">Mean time per answer</th></tr></thead>
        <tbody>{(["qwen_base", "qwen_retrieval", "qwen_trained", "qwen_retrained"] as QwenArmId[]).map(arm => {
          const l = learned(arm);
          return <tr key={arm}>
            <th scope="row">{q.arms[arm].title}</th>
            <td className="data-table__num">{l ? `${ms(l.wall_ms)} (${formatCount(l.recipe.updates)} updates)` : "none"}</td>
            <td className="data-table__num">{l ? formatBytes(l.adapter.float32_bytes) : "none"}</td>
            <td className="data-table__num">{formatCount(Math.round(mean(arm, row => row.answer.input_tokens)))}</td>
            <td className="data-table__num">{formatCount(Math.round(mean(arm, row => row.answer.output_tokens)))}</td>
            <td className="data-table__num">{ms(mean(arm, row => row.answer.wall_ms))}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <p className="section__note">The base has {formatCount(record.base.parameters)} <GlossaryTerm term="Parameter">weights</GlossaryTerm>; opening it took {ms(record.base.open_ms)}. An adapter is
      {" "}{formatCount(record.learning.trained.adapter.elements)} numbers, counted as 32-bit floats (4 bytes each); it was never written to disk.
      Training <GlossaryTerm term="Loss">loss</GlossaryTerm> on snapshot 1 went from {record.learning.trained.losses[0]?.loss.toFixed(3)} to {record.learning.trained.losses.at(-1)?.loss.toFixed(3)}.
      Peak memory was not measured. Times were measured while anything else on this computer was also running.</p>
  </>;
}

function Spread({ overview }: { overview: Overview }) {
  const q = overview.qwen;
  const right = (run: QwenSummary, arm: QwenArmId, after = false) => (after ? run.right_after : run.right)[arm]?.right ?? 0;
  return <TableScroll label="Saved Qwen runs">
    <table className="data-table ll-spread">
      <caption>Your Qwen runs side by side: right answers of 7</caption>
      <thead><tr><th scope="col">Saved</th><th scope="col" className="data-table__num">Seed</th>
        {q.before.map(arm => <th key={arm} scope="col" className="data-table__num">{q.arms[arm].title.split(".")[0]}, snapshot 1</th>)}
        {q.after.map(arm => <th key={`after-${arm}`} scope="col" className="data-table__num">{arm === "qwen_retrained" ? "C retrained" : q.arms[arm].title.split(".")[0]}, snapshot 2</th>)}
      </tr></thead>
      <tbody>{q.runs.map(run => <tr key={run.id}>
        <th scope="row">{formatDate(run.created_at)}</th><td className="data-table__num">{run.seed}</td>
        {q.before.map(arm => <td key={arm} className="data-table__num">{right(run, arm)}</td>)}
        {q.after.map(arm => <td key={`after-${arm}`} className="data-table__num">{right(run, arm, true)}</td>)}
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}
