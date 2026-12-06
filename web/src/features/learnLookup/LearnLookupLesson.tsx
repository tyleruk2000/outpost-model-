/**
 * Learn the notes or look them up: the same fixed questions asked of a model trained on
 * the notes and of a model given retrieved notes in its input. Every number on the page
 * comes from the person's own saved run. Opening the page trains nothing.
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount, formatDate, formatLearningRate } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { countNumber } from "../../components/partNumbers";
import { LearningFlow } from "../../components/LearningFlow";
import { LineChart } from "../../components/LineChart";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { SummaryStrip } from "../../components/SummaryStrip";
import { TableScroll } from "../../components/TableScroll";
import { guideHref } from "../guides/guideSlugs";
import { overviewKey, overviewQuery, readJob, runQuery, startRun, stopJob,
  type ArmId, type Job, type Kind, type Overview, type Question, type Row, type RunRecord, type Summary, type Verdict } from "./api";
import "./learnLookup.css";

export const learnLookupGuide = guideHref("docs/concepts/learn-or-look-up.md");
// The largest seed the server accepts (server/modellab/learn_lookup/runs.py MAX_SEED).
const MAX_SEED = 999;

export const KIND_TITLES: Record<Kind, string> = {
  once: "Stated once", many: "Stated three times", reworded: "Asked in other words",
  changed: "Changed between snapshots", absent: "Not in the notes",
};
const VERDICT: Record<Verdict, { mark: string; word: string }> = {
  right: { mark: "✓", word: "right" }, wrong: { mark: "✗", word: "wrong" }, unchecked: { mark: "?", word: "could not check" },
};
const STAGE_TITLES: Record<string, string> = {
  checking: "Checking that no question is in any training text", base: "Training the base model on practice text",
  reading: "Checking whether the base reads a passage",
  scratch: "Training model A from scratch on snapshot 1", trained: "Training a copy of the base on snapshot 1 (model C)",
  asking: "Asking every question of the four arms", retrained: "Retraining a fresh copy of the base on snapshot 2",
  asking_after: "Asking again after the note changed", saving: "Saving the record",
};

export const ms = (value: number) => value >= 120_000 ? `${Math.floor(value / 60_000)} min ${Math.round((value % 60_000) / 1000)} s`
  : value >= 10_000 ? `${formatCount(Math.round(value / 1000))} s`
  : value >= 1000 ? `${(Math.round(value / 100) / 10).toLocaleString("en-GB")} s`
  : value >= 10 ? `${formatCount(Math.round(value))} ms` : `${(Math.round(value * 10) / 10).toLocaleString("en-GB")} ms`;
const short = (sha: string) => sha.slice(0, 12);

export function LearnLookupLesson() {
  const overview = useQuery(overviewQuery());
  if (overview.isPending) return <Loading label="Opening the learn-or-look-up lesson" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  return <Lesson overview={overview.data} />;
}

function Lesson({ overview }: { overview: Overview }) {
  const client = useQueryClient();
  const [jobId, setJob] = useState(overview.active?.id ?? "");
  const [chosen, setChosen] = useState("");
  // A run started here takes focus to its Stop button: the pressed button is disabled while it runs.
  const [startedHere, setStartedHere] = useState("");
  const start = useMutation({ mutationFn: (seed: number) => startRun(seed), onSuccess: job => { setJob(job.id); setStartedHere(job.id); client.setQueryData(["learnLookup", "job", job.id], job); } });
  const job = useQuery({
    queryKey: ["learnLookup", "job", jobId], queryFn: () => readJob(jobId), enabled: !!jobId,
    refetchInterval: query => query.state.data && !["running", "stopping"].includes(query.state.data.state) ? false : 500,
  });
  const stop = useMutation({ mutationFn: stopJob, onSuccess: next => client.setQueryData(["learnLookup", "job", next.id], next) });
  const running = !!job.data && ["running", "stopping"].includes(job.data.state);
  const finished = job.data && !running ? job.data : undefined;
  useEffect(() => {
    if (!finished) return;
    if (finished.run_id) setChosen(finished.run_id);
    void client.invalidateQueries({ queryKey: overviewKey });
  }, [client, finished?.id, finished?.state]); // eslint-disable-line react-hooks/exhaustive-deps

  const shownId = chosen && overview.runs.some(run => run.id === chosen) ? chosen : overview.runs[0]?.id ?? "";
  const record = useQuery(runQuery(shownId));
  const latest = overview.runs[0];
  const nextSeed = overview.runs.length ? Math.min(MAX_SEED, Math.max(...overview.runs.map(run => run.seed)) + 1) : 0;

  return <div className="kb-stack learn-lookup">
    <section className="kb-panel" aria-labelledby="ll-title">
      <div className="kb-head"><h2 id="ll-title">Learn the notes or look them up</h2><Link to={learnLookupGuide}>Learn or look up guide</Link></div>
      <p>A team wants a model to answer questions about its own notes. There are two ways to give the model those notes. It can
        be <strong>trained on them</strong> (<GlossaryTerm term="Fine-tuning">fine-tuning</GlossaryTerm>): the notes change the
        model’s <GlossaryTerm term="Parameter">weights</GlossaryTerm>, the numbers it computes with. Or the notes can be
        <strong> looked up</strong> each time a question is asked (<GlossaryTerm term="Retrieval-augmented generation">retrieval-augmented
        generation</GlossaryTerm>, RAG): a search finds the most relevant note and places its text in the model’s input, and the
        weights stay as they were.</p>
      <p>This page asks the same seven questions both ways, on the lab’s own small models, and checks every answer. Then one note
        changes, and you can see which approach notices.</p>
      <p className="note">These are tiny models (under a million weights) trained on this computer’s processor on a few made-up notes. They show
        how each approach works and what it costs on this computer. They do not show how well a large model would do.</p>
    </section>

    <section className="kb-panel" aria-labelledby="ll-paths">
      <h2 id="ll-paths">Two ways to give a model the notes</h2>
      <p className="section__note">{record.data ? "Numbers from the comparison shown below." : "Run the comparison to fill these in with your own numbers."}</p>
      <Paths record={record.data} overview={overview} />
    </section>

    <NotesAndQuestions overview={overview} />

    <section className="kb-panel" aria-labelledby="ll-run">
      <h2 id="ll-run">Run the comparison</h2>
      <RunExplanation overview={overview} lastMs={latest?.wall_ms} />
      <div className="kb-actions">
        <Explained action="learnLookup.run.start">
          {control => <button {...control} type="button" className="button button--primary" disabled={running || start.isPending}
            onClick={() => start.mutate(0)}>Run the comparison</button>}
        </Explained>
        {overview.runs.length > 0 && <Explained action="learnLookup.run.repeat">
          {control => <button {...control} type="button" className="button" disabled={running || start.isPending}
            onClick={() => start.mutate(nextSeed)}>Repeat with another seed</button>}
        </Explained>}
      </div>
      <p className="section__note">Run the comparison uses seed 0{overview.runs.length > 0 ? `; Repeat with another seed uses seed ${nextSeed}` : ""}. The seed draws each model’s first random weights and which stretches of
        text each training update reads; the practice text, notes and questions stay the same. Repeating with other seeds shows how much
        the answers depend on chance.</p>
      {start.isError && <ErrorState error={start.error} />}
      {job.isError && <ErrorState error={job.error} retry={() => void job.refetch()} />}
      {job.data && <LiveJob job={job.data} overview={overview} lastMs={latest?.wall_ms} onStop={() => stop.mutate(job.data!.id)} stopping={stop.isPending}
        claimFocus={startedHere === job.data.id} />}
      {stop.isError && <ErrorState error={stop.error} />}
    </section>

    <section className="kb-panel" aria-labelledby="ll-results">
      <h2 id="ll-results">Results</h2>
      {!shownId ? <Empty title="No comparison yet" hint="Press Run the comparison above. Nothing is trained until you do." />
        : record.isPending ? <Loading label="Opening the saved comparison" />
          : record.isError ? <ErrorState error={record.error} retry={() => void record.refetch()} />
            : <Results record={record.data} overview={overview} />}
      {overview.runs.length > 0 && <Spread overview={overview} />}
      {overview.runs.length > 1 && <Explained id="learnLookup.saved.choose">
        {control => <label className="kb-single-field">Saved comparison<select {...control} value={shownId}
          onChange={event => setChosen(event.target.value)}>
          {overview.runs.map(run => <option key={run.id} value={run.id}>{formatDate(run.created_at)}</option>)}
        </select></label>}
      </Explained>}
      {overview.runs.length > 0 && <p className="section__note">{formatCount(overview.runs_total)} saved
        {overview.runs_total === 1 ? " comparison" : " comparisons"}. Delete one on <Link to="/storage">Storage</Link>, which shows what
        will be removed before it does.</p>}
    </section>

    <QwenPanel overview={overview} />

    <section className="kb-panel" aria-labelledby="ll-code">
      <h2 id="ll-code">The code that does it</h2>
      <p className="section__note">How one run trains the models and asks every question of each arm.</p>
      <CodeExcerpt name="learn_lookup_arms" />
    </section>

    <section className="kb-panel" aria-labelledby="ll-practice">
      <h2 id="ll-practice">How this is done in real work</h2>
      <p>Lewis and others (2020) introduced retrieval-augmented generation. They describe knowledge stored in a model’s <GlossaryTerm term="Parameter">parameters</GlossaryTerm> (its
        weights) and knowledge in an explicit memory the model reads, in their case an index of Wikipedia passages found by a
        search model, and list “updating their world knowledge” as an open problem for models that hold knowledge only in their
        weights (<a href="https://arxiv.org/abs/2005.11401">arXiv 2005.11401</a>, abstract read 6 December 2026).</p>
      <p>Ovadia and others (2023) compared the two for adding knowledge to larger models. Their abstract reports that RAG
        “consistently outperforms” unsupervised fine-tuning, that models “struggle to learn new factual information through
        unsupervised fine-tuning”, and that seeing “numerous variations of the same fact” in training may help
        (<a href="https://arxiv.org/abs/2312.05934">arXiv 2312.05934</a>, abstract read 6 December 2026). Model C here is that kind of
        training: plain next-token training on the notes’ text.</p>
      <p className="section__note">Where the lab differs: one tiny model and five notes, against models with hundreds of millions to
        billions of weights and benchmarks of thousands of questions. The lab’s search is word matching (<GlossaryTerm term="BM25">BM25</GlossaryTerm>) over whole notes.</p>
    </section>
  </div>;
}

function NotesAndQuestions({ overview }: { overview: Overview }) {
  const before = overview.snapshots["1"], after = overview.snapshots["2"];
  return <section className="kb-panel" aria-labelledby="ll-notes">
    <h2 id="ll-notes">The notes and the questions</h2>
    <p className="section__note">“{overview.collection}”: five short notes written for this lesson, kept as two numbered
      snapshots. Snapshot 2 is snapshot 1 with one fact changed.</p>
    <ul className="ll-notes" aria-label="Notes in snapshot 1, with the change in snapshot 2">
      {before.map((note, index) => {
        const changed = after[index] && after[index].text !== note.text;
        return <li key={note.name} className="ll-note" data-changed={changed || undefined}>
          <span className="ll-note__name">{note.name}</span>
          <span className="ll-note__text">{note.text}</span>
          {changed && <span className="ll-note__change"><strong>Changed in snapshot 2:</strong> {after[index]!.text.split("\n")[0]}</span>}
        </li>;
      })}
    </ul>
    <TableScroll label="The seven fixed questions">
      <table className="data-table ll-questions">
        <caption>The seven fixed questions</caption>
        <thead><tr><th scope="col">Kind and question</th><th scope="col">Right answer</th><th scope="col">Why it is here</th></tr></thead>
        <tbody>{overview.questions.map(item => <tr key={item.id}>
          <th scope="row"><span className="ll-kind">{KIND_TITLES[item.kind]}</span>{item.text}</th>
          <td>{item.expected["1"] === item.expected["2"] ? item.expected["1"] : `${item.expected["1"]} (snapshot 1), ${item.expected["2"]} (snapshot 2)`}</td>
          <td>{item.why}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <details className="kb-details">
      <summary>How an answer is checked</summary>
      <p>{overview.questions[0]?.rule}</p>
      <p>The questions never appear in any text a model trains on. The run checks this before it trains and refuses to go on if
        one does (<GlossaryTerm term="Data leakage">data leakage</GlossaryTerm>).</p>
    </details>
  </section>;
}

function Paths({ record, overview }: { record?: RunRecord; overview: Overview }) {
  const notes = record?.texts.notes_1;
  const trained = record?.models.trained;
  const servers = record?.before.find(row => row.arm === "retrieval" && row.question_id === "servers");
  const tuned = record?.before.find(row => row.arm === "trained" && row.question_id === "servers");
  const question = overview.questions.find(item => item.id === "servers")?.text ?? "";
  return <div className="ll-paths">
    <LearningFlow label="Learn: train the model on the notes (arm C)" steps={[
      { label: "Notes", visual: "text", why: "The text the model should know.",
        detail: notes ? `${formatCount(notes.characters)} characters, ${formatCount(notes.tokens)} tokens (one per character)` : "Snapshot 1’s five notes" },
      { label: "Training", visual: "adjust", why: "Each update nudges every weight so the next character of the notes becomes more likely.",
        detail: trained?.training ? `${formatCount(trained.training.steps)} updates in ${ms(trained.training.wall_ms)}` : `${formatCount(overview.recipe.notes_steps)} updates` },
      { label: "Changed weights", visual: "layers", why: "The notes now exist only as changes to these numbers.",
        detail: trained ? `${formatCount(trained.parameters)} weights, ${formatBytes(trained.bytes)}; fingerprint (SHA-256 of the weights) ${short(trained.sha256)}, started from the base’s ${short(trained.started_from ?? "")}` : "A new copy of the weights" },
      { label: "Answer", visual: "chat", why: "The question alone goes in; nothing from the notes is in the input.",
        detail: tuned ? `“${question}” → “${tuned.check.read || "(nothing)"}”` : question },
    ]} />
    <LearningFlow label="Look up: search the notes and put the best one in the input (arm D)" steps={[
      { label: "Question", visual: "text", why: "The search starts from the question’s words.", detail: question },
      { label: "Search", visual: "scores", why: "BM25 scores every note by the question’s words it contains, rarer words counting more.",
        detail: servers?.search ? `${servers.search.ranked.length} notes scored in ${ms(servers.search.wall_ms)}; top: ${servers.search.chosen[0]?.name ?? "none"}` : "BM25 over the five notes" },
      { label: "Input", visual: "append", why: "The chosen note’s text is placed before the question.",
        detail: servers ? `${formatCount(servers.answer.input_tokens)} input tokens, passage included` : "Instructions, passage [1], question" },
      { label: "Unchanged model", visual: "layers", why: "The base model’s weights are not touched.",
        detail: record ? `Base fingerprint (SHA-256 of the weights) ${short(record.models.base.sha256)}, ${record.base_unchanged ? "the same after answering" : "changed, which should not happen"}` : "The base model" },
      { label: "Answer", visual: "chat", why: "It can only use the note if it learned to read passages.",
        detail: servers ? `“${servers.check.read || "(nothing)"}”` : "" },
    ]} />
  </div>;
}

function RunExplanation({ overview, lastMs }: { overview: Overview; lastMs?: number }) {
  const r = overview.recipe;
  return <>
    <p>One press does all of this on this computer’s processor, in order:</p>
    <ol className="ll-steps">
      <li><strong>Base model (B).</strong> A GPT with random weights trains for {formatCount(r.base_steps)} updates on practice text the lab
        writes ({formatCount(r.practice_items)} pieces in the same question layout). Most pieces put one note about a made-up or unfamiliar
        name in the input and ask about it, in several wordings, so the only way to answer is to read the passage. Others ask about twenty
        fixed teams from memory, ask something no note says (answered “unknown”), or count and name the digits, so that the model can
        tell one digit from another. It never sees Falcon.</li>
      <li><strong>Reading check.</strong> The base is asked {formatCount(r.reading_items)} new questions in the shape of the Falcon ones, about
        names no practice piece mentions, each with the answer in its passage. This measures whether it learned to read a passage,
        which D depends on.</li>
      <li><strong>From scratch (A).</strong> Another GPT with random weights trains for {formatCount(r.notes_steps)} updates on snapshot 1’s
        notes alone.</li>
      <li><strong>Base trained on the notes (C).</strong> A copy of B trains for the same {formatCount(r.notes_steps)} updates on the same
        notes (<GlossaryTerm term="Continued pretraining">continued pretraining</GlossaryTerm>: the same next-token training, from B’s weights).</li>
      <li><strong>Base with retrieval (D).</strong> B itself, unchanged, with the best-matching note placed in its input.</li>
      <li><strong>The note changes.</strong> Snapshot 2 says 5 servers. C is asked again as it is; D searches snapshot 2; and a fresh copy
        of B is trained on snapshot 2, to measure what keeping a trained model up to date costs.</li>
    </ol>
    <p className="section__note">{lastMs != null ? `Your last comparison took ${ms(lastMs)} in all.` : "How long it takes has not been measured on this computer yet."} The
      knowledge-base lab waits while it runs. Stop discards everything; a finished run saves one record and no model files.</p>
    <details className="kb-details">
      <summary>Every setting the run uses</summary>
      <dl className="ll-recipe">
        <div><dt>Model shape</dt><dd>{r.n_layer} layers, {r.n_head} heads, width {r.n_embd}, context {formatCount(r.block_size)} tokens</dd></div>
        <div><dt>Tokeniser</dt><dd>One token per character, built from the training texts</dd></div>
        <div><dt>Base training</dt><dd>{formatCount(r.base_steps)} updates of {r.base_batch} windows of {formatCount(r.block_size)} characters{r.windows_at_pieces ? ", each starting at the start of a practice piece" : ""};
          learning rate rising to {formatLearningRate(r.base_rate)} over {formatCount(r.base_warmup)} updates, then falling along a cosine to a tenth of that;
          {" "}{formatCount(r.practice_items)} practice pieces (practice seed {r.practice_seed})</dd></div>
        <div><dt>Notes training</dt><dd>{formatCount(r.notes_steps)} updates of {r.notes_batch} windows of {formatCount(r.notes_window)} characters; learning rate {formatLearningRate(r.notes_rate)} from the base, {formatLearningRate(r.scratch_rate)} from scratch</dd></div>
        <div><dt>Retrieval</dt><dd>BM25 over whole notes, the top {r.passages} placed in the input</dd></div>
        <div><dt>Answers</dt><dd>Greedy (the most likely character each time), up to {r.max_new_tokens} characters or a line break</dd></div>
      </dl>
    </details>
  </>;
}

function LiveJob({ job, overview, lastMs, onStop, stopping, claimFocus }: {
  job: Job; overview: Overview; lastMs?: number; onStop: () => void; stopping: boolean; claimFocus: boolean;
}) {
  const running = job.state === "running" || job.state === "stopping";
  const stopButton = useRef<HTMLButtonElement>(null);
  const outcome = useRef<HTMLParagraphElement>(null);
  const wasRunning = useRef(running);
  // Before paint: Stop takes focus when this page started the run; when the run ends and
  // Stop is gone, the outcome line takes it, so focus never falls to the page body.
  useLayoutEffect(() => {
    if (claimFocus && running) stopButton.current?.focus();
  }, [claimFocus, job.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useLayoutEffect(() => {
    const ended = wasRunning.current && !running;
    wasRunning.current = running;
    const lost = !document.activeElement || document.activeElement === document.body;
    if (ended && (claimFocus || lost)) outcome.current?.focus();
  }, [running]); // eslint-disable-line react-hooks/exhaustive-deps
  const index = overview.stages.indexOf(job.stage);
  // The job is read again every half second while it runs, so this stays current.
  const elapsed = Date.now() - Date.parse(job.started_at);
  return <div className="ll-live" role="status" aria-live="polite">
    <p ref={outcome} tabIndex={-1}><strong>{job.state === "running" ? "Running" : job.state === "stopping" ? "Stopping" : job.state === "complete" ? "Finished and saved"
      : job.state === "stopped" ? "Stopped: nothing was saved" : "Failed"}</strong>
      {running && <> · step {countNumber(index)} of {overview.stages.length}: {STAGE_TITLES[job.stage] ?? job.stage}
        {job.total ? ` (${formatCount(job.done ?? 0)} of ${formatCount(job.total)} updates)` : ""}</>}</p>
    {running && job.total ? <progress max={job.total} value={job.done ?? 0} aria-label="Updates in this step" /> : null}
    {running && Number.isFinite(elapsed) && elapsed >= 0 && <p className="section__note">{ms(elapsed)} so far.
      {lastMs != null ? ` Your last comparison took ${ms(lastMs)} in all; training the base is most of it.` : " Training the base is most of the time."}</p>}
    {job.error && <ErrorState error={new ApiError({ status: 0, code: job.error.code, message: job.error.message, hint: job.error.hint })} />}
    {running && <Explained action="learnLookup.run.stop">
      {control => <button {...control} ref={stopButton} type="button" className="button" aria-disabled={stopping || job.state === "stopping" || undefined}
        onClick={() => { if (!stopping && job.state !== "stopping") onStop(); }}>Stop the comparison</button>}
    </Explained>}
  </div>;
}

function tally(rows: Row[], arm: ArmId) {
  const own = rows.filter(row => row.arm === arm);
  return { right: own.filter(row => row.check.verdict === "right").length, total: own.length };
}

function Results({ record, overview }: { record: RunRecord; overview: Overview }) {
  const [selected, setSelected] = useState<{ part: "before" | "after"; arm: ArmId; question: string }>(
    { part: "before", arm: "retrieval", question: "servers" });
  const detail = useRef<HTMLElement>(null);
  const [moved, setMoved] = useState(false);
  // Bring the chosen answer's evidence into view and focus it before paint.
  useLayoutEffect(() => {
    if (!moved) return;
    detail.current?.focus({ preventScroll: true });
    detail.current?.scrollIntoView?.({ block: "nearest" });
    setMoved(false);
  }, [moved]);
  const choose = (part: "before" | "after", arm: ArmId, question: string) => { setSelected({ part, arm, question }); setMoved(true); };
  const row = record[selected.part].find(item => item.arm === selected.arm && item.question_id === selected.question);
  const changedAfter = (arm: ArmId) => record.after.find(item => item.arm === arm && item.kind === "changed");
  return <>
    <p className="section__note">Saved {formatDate(record.created_at)} · {record.machine.system} {record.machine.machine}, {record.machine.device === "cpu" ? <GlossaryTerm term="CPU">CPU</GlossaryTerm> : record.machine.device},
      PyTorch {record.machine.torch}, {record.machine.torch_threads} {record.machine.torch_threads === 1 ? "thread" : "threads"}, seed {record.recipe.seed} · {ms(record.timing.wall_ms)} in all. Times were measured
      while anything else on this computer was also running. The same settings, seed and thread count give the same answers again.
      Another seed, or another thread count (which rounds the sums differently), can change which answers are right: “Your
      comparisons side by side” below shows by how much.</p>
    <SummaryStrip label="Right answers by arm, snapshot 1" items={overview.before.map(arm => {
      const { right, total } = tally(record.before, arm);
      return { label: overview.arms[arm].title, value: `${right} of ${total}`, detail: `right; ${overview.arms[arm].notes_in === "weights" ? "notes in the weights" : overview.arms[arm].notes_in === "input" ? "notes in the input" : "no notes"}` };
    })} />

    <Notice record={record} overview={overview} />

    <h3>Every answer, snapshot 1</h3>
    <p className="section__note">Each cell is a saved answer: ✓ right, ✗ wrong, ? could not check, then the text that was read.
      Choose a cell to see the exact input, what the search found and why it was marked so.</p>
    <Matrix rows={record.before} arms={overview.before} overview={overview} part="before" selected={selected} onChoose={choose} />

    <h3>After the note changed</h3>
    <p className="section__note">The same questions against snapshot 2, where Falcon has 5 servers. Model C was trained on snapshot 1 and
      is asked as it is. D searches snapshot 2. The last column is a fresh copy of the base trained on snapshot 2.</p>
    <Matrix rows={record.after} arms={overview.after} overview={overview} part="after" selected={selected} onChoose={choose} />
    <Keeping record={record} old={changedAfter("trained")} looked={changedAfter("retrieval")} />

    <section ref={detail} tabIndex={-1} className="ll-detail" aria-labelledby="ll-detail-title">
      {row ? <Detail row={row} overview={overview} /> : <Empty title="Choose an answer" hint="Choose a cell in either table." />}
    </section>

    <Costs record={record} overview={overview} />
    <LossCharts record={record} />
  </>;
}

const BEFORE_IDS: ArmId[] = ["scratch", "base", "trained", "retrieval"];
const ARM_LETTERS: Partial<Record<ArmId, string>> = { scratch: "A", base: "B", trained: "C", retrieval: "D" };

/** Every saved comparison in one table, so the person sees how much the answers move between seeds and thread counts. */
function Spread({ overview }: { overview: Overview }) {
  const runs = overview.runs;
  const right = (run: Summary, arm: ArmId) => run.right[arm]?.right ?? 0;
  const total = (run: Summary, arm: ArmId) => { const c = run.right[arm]; return c ? c.right + c.wrong + c.unchecked : 0; };
  const followed = runs.filter(run => run.retrieval_after_changed === "right").length;
  const changed = overview.questions.find(item => item.kind === "changed");
  return <>
    <h3>Your comparisons side by side</h3>
    <p className="section__note">{runs.length === 1 ? "One saved comparison so far. Repeat with another seed to see how much the answers move."
      : `${formatCount(runs.length)} saved comparisons. ${BEFORE_IDS.map(arm => {
        const values = runs.map(run => right(run, arm));
        const low = Math.min(...values), high = Math.max(...values);
        return `${ARM_LETTERS[arm]} got ${low === high ? low : `${low} to ${high}`} right`;
      }).join(", ")} (of ${total(runs[0]!, "retrieval")}, snapshot 1). After the note changed, D wrote the new answer (${changed?.expected["2"] ?? ""}) in ${formatCount(followed)} of ${formatCount(runs.length)}.`}</p>
    <TableScroll label="Saved comparisons">
      <table className="data-table ll-spread">
        <caption>Saved comparisons: right answers of {total(runs[0]!, "retrieval")} against snapshot 1</caption>
        <thead><tr><th scope="col">Saved</th><th scope="col" className="data-table__num">Seed</th><th scope="col" className="data-table__num">Threads</th>
          <th scope="col" className="data-table__num">Reading check</th>
          {BEFORE_IDS.map(arm => <th key={arm} scope="col" className="data-table__num">{ARM_LETTERS[arm]}</th>)}
          <th scope="col">D after the change</th></tr></thead>
        <tbody>{runs.map(run => <tr key={run.id}>
          <th scope="row">{formatDate(run.created_at)}</th>
          <td className="data-table__num">{run.seed}</td><td className="data-table__num">{run.threads}</td>
          <td className="data-table__num">{run.reading ? `${run.reading.right} of ${run.reading.asked}` : "—"}</td>
          {BEFORE_IDS.map(arm => <td key={arm} className="data-table__num">{right(run, arm)}</td>)}
          <td>{run.retrieval_after_changed ? `${VERDICT[run.retrieval_after_changed].mark} ${VERDICT[run.retrieval_after_changed].word}` : "—"}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </>;
}

/** Plain sentences computed from the record: what the person's own run shows. */
function Notice({ record, overview }: { record: RunRecord; overview: Overview }) {
  const answerable = overview.questions.filter(item => item.kind !== "absent").map(item => item.id);
  const count = (arm: ArmId, ids: string[]) => record.before.filter(row => row.arm === arm && ids.includes(row.question_id) && row.check.verdict === "right").length;
  const absent = overview.questions.filter(item => item.kind === "absent").map(item => item.id);
  const looked = record.before.filter(row => row.arm === "retrieval" && answerable.includes(row.question_id));
  const held = looked.filter(row => row.search?.chosen[0]?.text.includes(row.check.expected));
  const used = held.filter(row => row.check.verdict === "right");
  const changed = record.after.filter(row => row.kind === "changed");
  const said = (arm: ArmId) => changed.find(row => row.arm === arm)?.check.read ?? "—";
  const reading = record.reading_check;
  const tuned = record.models.trained.training;
  return <div className="ll-notice">
    <h3>What your run shows</h3>
    <ul>
      <li><strong>Reading check</strong>: given {reading.asked} new passages that each held the answer, the base wrote that answer
        for {reading.right} of them. A model that ignored the passage would get about {Math.round(reading.by_chance)} right by luck. D
        can use its passage only as well as the base reads one.</li>
      {overview.before.map(arm => <li key={arm}><strong>{overview.arms[arm].title}</strong>: {count(arm, answerable)} of {answerable.length} questions
        the notes answer, and {count(arm, absent)} of {absent.length} they do not.</li>)}
      <li>In {held.length} of {looked.length} answerable questions the note the search put into D’s input held the right answer; the model
        wrote that answer in {used.length} of them. A passage helps only if the model reads it.</li>
      <li>After the note changed to 5 servers: C (trained on the old note) wrote “{said("trained")}”, D (searching the new note) wrote
        “{said("retrieval")}”, and the base retrained on the new note wrote “{said("retrained")}”.</li>
      {tuned && <li><strong>Why C often writes pieces of the notes</strong>: C’s {formatCount(tuned.steps)} updates read {formatCount(tuned.tokens_seen)} characters
        of the {formatCount(tuned.text_tokens)}-character notes, about {formatCount(Math.round(tuned.tokens_seen / tuned.text_tokens))} times over,
        at a constant learning rate of {formatLearningRate(tuned.rate)}. The notes hold no question with its answer, so this training makes the
        notes’ own text more likely after any input, and C can continue a question with a stretch of a note instead of an answer.
        The servers and the floor are each written once in the notes, the meeting day three times. The guide lists the gentler
        training settings that were also tried, and what they gave.</li>}
    </ul>
  </div>;
}

function Matrix({ rows, arms, overview, part, selected, onChoose }: { rows: Row[]; arms: ArmId[]; overview: Overview; part: "before" | "after";
  selected: { part: string; arm: ArmId; question: string }; onChoose: (part: "before" | "after", arm: ArmId, question: string) => void }) {
  const caption = part === "before" ? "Answers against snapshot 1" : "Answers against snapshot 2";
  return <TableScroll label={caption}>
    <table className="data-table ll-matrix">
      <caption>{caption}</caption>
      <thead><tr><th scope="col">Question</th>{arms.map(arm => <th key={arm} scope="col">{overview.arms[arm].title}</th>)}</tr></thead>
      <tbody>{overview.questions.map(item => <tr key={item.id}>
        <th scope="row"><span className="ll-kind">{KIND_TITLES[item.kind]}</span>{item.text}
          <span className="ll-expected">Right: {item.expected[part === "before" ? "1" : "2"]}</span></th>
        {arms.map(arm => {
          const row = rows.find(r => r.arm === arm && r.question_id === item.id);
          if (!row) return <td key={arm}>Not asked</td>;
          const verdict = VERDICT[row.check.verdict];
          const on = selected.part === part && selected.arm === arm && selected.question === item.id;
          return <td key={arm}>
            <button type="button" className="ll-cell" data-verdict={row.check.verdict} aria-pressed={on} data-no-explain="selection"
              aria-label={`${overview.arms[arm].title}, ${item.text}: ${verdict.word}, read “${row.check.read}”`}
              onClick={() => onChoose(part, arm, item.id)}>
              <span className="ll-cell__mark" aria-hidden="true">{verdict.mark}</span>
              <span className="ll-cell__word">{verdict.word}</span>
              <span className="ll-cell__text">{row.check.read || "(nothing)"}</span>
            </button>
          </td>;
        })}
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

function Keeping({ record, old, looked }: { record: RunRecord; old?: Row; looked?: Row }) {
  const retrain = record.models.retrained.training;
  return <dl className="ll-keeping" aria-label="What keeping up with the change cost">
    <div><dt>Model C, trained on the old note</dt><dd>{old ? `read “${old.check.read}” (${VERDICT[old.check.verdict].word}; snapshot 2 says ${old.check.expected})` : "—"}</dd></div>
    <div><dt>Retrieval after the change</dt><dd>{looked ? `read “${looked.check.read}” (${VERDICT[looked.check.verdict].word}) from ${looked.search?.chosen[0]?.name ?? "no note"}` : "—"}</dd></div>
    <div><dt>To keep retrieval up to date</dt><dd>search the new snapshot: {ms(record.reindex_ms)} to score all five notes again</dd></div>
    <div><dt>To keep the trained model up to date</dt><dd>{retrain ? `train again: ${formatCount(retrain.steps)} updates, ${ms(retrain.wall_ms)}, and a new ${formatBytes(record.models.retrained.bytes)} copy of the weights` : "—"}</dd></div>
  </dl>;
}

function Detail({ row, overview }: { row: Row; overview: Overview }) {
  const question = overview.questions.find(item => item.id === row.question_id) as Question;
  const verdict = VERDICT[row.check.verdict];
  return <>
    <h3 id="ll-detail-title">{overview.arms[row.arm].title}: “{question.text}” (snapshot {row.snapshot})</h3>
    <dl className="ll-recipe">
      <div><dt>Verdict</dt><dd><span className="ll-verdict" data-verdict={row.check.verdict}>{verdict.mark} {verdict.word}</span>
        {row.check.reason ? ` because ${row.check.reason}` : row.check.how ? `: read ${row.check.found}, ${row.check.how}` : ""}. Right answer: {row.check.expected}.</dd></div>
      <div><dt>Weights</dt><dd>{overview.arms[row.arm].weights}</dd></div>
      <div><dt>Cost</dt><dd>{formatCount(row.answer.input_tokens)} input <GlossaryTerm term="Token">tokens</GlossaryTerm>{row.answer.dropped_input_tokens ? ` (${formatCount(row.answer.dropped_input_tokens)} oldest dropped: the model reads at most ${formatCount(overview.recipe.block_size)})` : ""},
        {" "}{formatCount(row.answer.output_tokens)} output tokens, {ms(row.answer.wall_ms)}; stopped at {row.answer.stopped === "line_break" ? "a line break" : "the token limit"}</dd></div>
    </dl>
    {row.search && <>
      <h4>What the search found</h4>
      <p className="section__note">Words matched: {row.search.terms.join(", ") || "none"}. The top {overview.recipe.passages} with a score above 0 went into the input.
        A high score means shared words, not that the note answers the question.</p>
      <TableScroll label="Notes ranked by BM25 score">
        <table className="data-table">
          <caption>Notes ranked by BM25 score</caption>
          <thead><tr><th scope="col">Rank</th><th scope="col">Note</th><th scope="col" className="data-table__num">Score</th><th scope="col">Text</th></tr></thead>
          <tbody>{row.search.ranked.map(item => <tr key={item.name} data-chosen={row.search!.chosen.some(c => c.name === item.name) || undefined}>
            <td>{item.rank ?? "no match"}</td><td>{item.name}</td><td className="data-table__num">{item.score.toFixed(3)}</td><td>{item.text}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </>}
    <h4>The exact input, and what came back</h4>
    <pre className="ll-text" tabIndex={0} aria-label="The exact input text">{row.prompt}<mark className="ll-output">{row.answer.output}</mark></pre>
    <p className="section__note">The highlighted part is what the model wrote. Only the text up to the first line break is checked.</p>
    <details className="kb-details"><summary>The whole checking rule</summary><p>{row.check.rule}</p></details>
  </>;
}

function Costs({ record, overview }: { record: RunRecord; overview: Overview }) {
  const model = (arm: ArmId) => record.models[arm === "retrieval" ? "base" : arm as "base" | "scratch" | "trained" | "retrained"];
  const average = (arm: ArmId, pick: (row: Row) => number) => {
    const own = record.before.filter(row => row.arm === arm);
    return own.length ? own.reduce((sum, row) => sum + pick(row), 0) / own.length : 0;
  };
  return <>
    <h3>What each arm cost</h3>
    <TableScroll label="Cost of each arm">
      <table className="data-table ll-costs">
        <caption>Cost of each arm, measured in this run</caption>
        <thead><tr><th scope="col">Arm</th><th scope="col">Where the notes went</th><th scope="col" className="data-table__num">Training updates</th>
          <th scope="col" className="data-table__num">Training time</th><th scope="col" className="data-table__num">Weights</th>
          <th scope="col" className="data-table__num">Mean input tokens</th><th scope="col" className="data-table__num">Mean answer time</th></tr></thead>
        <tbody>{overview.before.map(arm => {
          const m = model(arm);
          return <tr key={arm}>
            <th scope="row">{overview.arms[arm].title}</th>
            <td>{overview.arms[arm].notes_in === "weights" ? "into the weights" : overview.arms[arm].notes_in === "input" ? "into the input, each question" : "nowhere"}</td>
            <td className="data-table__num">{arm === "retrieval" ? "none (uses B)" : m.training ? formatCount(m.training.steps) : "—"}</td>
            <td className="data-table__num">{arm === "retrieval" ? "none (uses B)" : m.training ? ms(m.training.wall_ms) : "—"}</td>
            <td className="data-table__num">{formatBytes(m.bytes)}{arm === "retrieval" ? " (shared with B)" : ""}</td>
            <td className="data-table__num">{formatCount(Math.round(average(arm, row => row.answer.input_tokens)))}</td>
            <td className="data-table__num">{ms(average(arm, row => row.answer.wall_ms))}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <p className="section__note">B and D share the base model, whose training took {ms(record.models.base.training?.wall_ms ?? 0)} for
      {" "}{formatCount(record.models.base.training?.steps ?? 0)} updates; C starts from it too. Weights are counted as 32-bit numbers
      ({formatCount(record.models.base.parameters)} of them, 4 bytes each). Peak memory was not measured. Retrieval adds the passage’s
      tokens to every question’s input; training adds nothing to the input but costs training time and a new copy of the weights.</p>
  </>;
}

function LossCharts({ record }: { record: RunRecord }) {
  const points = (losses: [number, number][] | undefined) => (losses ?? []).map(([x, y]) => ({ x, y }));
  const vocab = record.tokeniser.vocab_size;
  return <details className="kb-details">
    <summary>Training loss of each model</summary>
    <p className="section__note">Loss is the average of −ln(probability given to the right next character) over a batch. A model
      guessing evenly among {vocab} characters scores ln {vocab} ≈ {Math.log(vocab).toFixed(2)}. Low loss on the notes means the
      model predicts the notes’ text well; it does not mean it can answer questions about them.</p>
    <LineChart xLabel="Update" yLabel="Loss" series={[{ name: "Base on practice text", points: points(record.models.base.training?.losses), colour: 1 }]}
      references={[{ y: Math.log(vocab), label: `ln ${vocab}` }]} />
    <LineChart xLabel="Update" yLabel="Loss" series={[
      { name: "A from scratch, snapshot 1", points: points(record.models.scratch.training?.losses), colour: 2 },
      { name: "C from the base, snapshot 1", points: points(record.models.trained.training?.losses), colour: 3, dash: "6 3" },
      { name: "Base retrained, snapshot 2", points: points(record.models.retrained.training?.losses), colour: 4, dash: "2 3" },
    ]} references={[{ y: Math.log(vocab), label: `ln ${vocab}` }]} />
  </details>;
}

function QwenPanel({ overview }: { overview: Overview }) {
  const q = overview.qwen;
  return <section className="kb-panel" aria-labelledby="ll-qwen">
    <h2 id="ll-qwen">The same comparison on Qwen3-0.6B</h2>
    <p>The fair version uses one real pretrained model, the float Qwen3-0.6B bundle, for B, C and D. Those arms are not built: this page
      runs only the small models above, whether or not the bundle is in this lab.</p>
    <dl className="ll-recipe">
      <div><dt>Bundle in this lab</dt><dd>{q.bundle_present ? "Present (copied in by the chat-tuning lesson; its files are checked when that lesson uses them)." : "Not present."}</dd></div>
      <div><dt>Can run here</dt><dd>No. Answering knowledge-base questions with Qwen in float, and continued pretraining of Qwen on notes, need code
        in the chat-tuning lesson’s worker, whose files are pinned by reviewed evidence and change only after a review.</dd></div>
    </dl>
    <ol className="ll-steps">
      <li>{q.bundle_present ? "Done: the bundle is in this lab." : <>Bring the bundle in on the <Link to="/train/chat-tuning">chat model lesson</Link>: start Model lab with
        {" "}<code>MODELLAB_QWEN3_SOURCE</code> set to the folder holding it and press <em>Use a verified local copy</em>, or use that
        page’s owner-approved <em>Download the training model</em>. <GlossaryTerm term="Revision">Revision</GlossaryTerm> <code>{short(q.revision)}</code>.</>}</li>
      <li>Add the Qwen answer and continued-pretraining steps to the chat-tuning worker (listed for the next review of the pinned files).</li>
      <li>Build the Qwen arms into this lesson on those steps, asking the same questions. Until then, the comparison runs only the small models above.</li>
    </ol>
  </section>;
}
