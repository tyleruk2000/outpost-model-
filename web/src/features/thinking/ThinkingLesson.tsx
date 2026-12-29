/**
 * Thinking on and off: one authored question asked of a local Ollama model both ways,
 * shown as saved evidence. Nothing contacts Ollama until the person presses a button.
 */
import { LOCAL_ONLY_BLOCKED, OllamaLocalOnly } from "../../components/OllamaLocalOnly";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { connect, includedLoading, LISTED, overviewKey, overviewQuery, readJob, runQuery, startRun, stopJob, verdictOf,
  type Connection, type InstalledModel, type Job, type Overview, type RunRecord, type RunSummary, type Verdict } from "./api";
import { guideHref } from "../../content/guideSlugs";
import { ArmColumn, armTitle, TemplateLines, verdictTitle } from "./Evidence";
import "./thinking.css";
import { shortId } from "../../components/recordNames";

export const thinkingGuide = guideHref("docs/concepts/thinking-models.md");

/** The most saved runs the server lists in one request (`MAX_LISTED` in runs.py). */
const MAX_LISTED = 200;

export function ThinkingLesson() {
  const [listed, setListed] = useState(LISTED);
  const overview = useQuery({ ...overviewQuery(listed), placeholderData: keepPreviousData });
  if (overview.isPending) return <Loading label="Opening the thinking lesson" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  const older = listed < MAX_LISTED && overview.data.runs_total > overview.data.runs.length
    ? () => setListed(Math.min(MAX_LISTED, listed + LISTED)) : undefined;
  return <Lesson overview={overview.data} onOlder={older} loadingOlder={overview.isFetching && overview.isPlaceholderData} />;
}

const ms = (value: number | null) => value == null ? "—" : `${Math.round(value).toLocaleString("en-GB")} ms`;

function Lesson({ overview, onOlder, loadingOlder }: { overview: Overview; onOlder?: () => void; loadingOlder: boolean }) {
  const client = useQueryClient();
  const [questionId, setQuestion] = useState(overview.questions[0]?.id ?? "");
  const [modelKey, setModel] = useState("");
  const [jobId, setJob] = useState(overview.active?.id ?? "");
  const [shown, setShown] = useState<{ on?: string; off?: string }>({});
  const link = useMutation({ mutationFn: connect });
  const connection = link.data;
  const model = connection?.models.find(item => `${item.model}@${item.digest}` === modelKey);
  const question = overview.questions.find(item => item.id === questionId);
  const start = useMutation({ mutationFn: startRun, onSuccess: job => { setJob(job.id); client.setQueryData(["thinking", "job", job.id], job); } });
  const job = useQuery({
    queryKey: ["thinking", "job", jobId], queryFn: () => readJob(jobId), enabled: !!jobId,
    refetchInterval: query => query.state.data && !["running", "stopping"].includes(query.state.data.state) ? false : 400,
  });
  const stop = useMutation({ mutationFn: stopJob, onSuccess: next => client.setQueryData(["thinking", "job", next.id], next) });
  const running = !!job.data && ["running", "stopping"].includes(job.data.state);
  const finished = job.data && !running ? job.data : undefined;

  useEffect(() => {
    if (!finished) return;
    if (finished.run_id) setShown(old => ({ ...old, [finished.think ? "on" : "off"]: finished.run_id! }));
    void client.invalidateQueries({ queryKey: overviewKey });
  }, [client, finished?.id, finished?.state]); // eslint-disable-line react-hooks/exhaustive-deps

  const latest = (think: boolean) => overview.runs.find(run => run.question_id === questionId && run.think === think
    && (!model || run.model === model.model && run.digest === model.digest))?.id;
  const onId = shown.on && overview.runs.some(run => run.id === shown.on && run.question_id === questionId) ? shown.on : latest(true);
  const offId = shown.off && overview.runs.some(run => run.id === shown.off && run.question_id === questionId) ? shown.off : latest(false);
  const onRun = useQuery(runQuery(onId ?? ""));
  const offRun = useQuery(runQuery(offId ?? ""));
  const run = (think: boolean) => model && question && start.mutate({ question_id: question.id, model: model.model, digest: model.digest, think });
  const blocked = !model ? "Connect and choose an installed model first." : !connection?.local_only_attested
    ? LOCAL_ONLY_BLOCKED
    : running ? "A run is going. Wait for it or stop it." : null;

  return <div className="kb-stack thinking">
    <section className="kb-panel">
      <div className="kb-head"><h2>Thinking on and off</h2><Link to={thinkingGuide}>Thinking models guide</Link></div>
      <p>Some models write a section of text before their answer, often called thinking or reasoning. Here you ask one installed
        local model the same question twice, once with that section switched on and once with it off, and compare what came back,
        how many tokens it took, how long it took and whether the answer was right.</p>
      <p>The thinking text is output: the model writes it token by token, like the answer, and then reads it while writing the
        answer. It is not a record of the calculation inside the model. Studies of written-out reasoning found it can misstate
        the real reason for an answer (Turpin and others, 2023, on chain-of-thought prompting). The screen shows what came
        back; it cannot show why.</p>
    </section>

    <section className="kb-panel" aria-labelledby="thinking-connect">
      <h2 id="thinking-connect">1. Connect to the local model</h2>
      <p className="section__note">Asks the Ollama service on this computer for its installed models and their chat templates.
        It sends no question. Opening this page contacted nothing.</p>
      <Explained action="thinking.ollama.connect">
        {control => <button {...control} type="button" className="button" disabled={link.isPending || running}
          onClick={() => link.mutate()}>Connect to local Ollama</button>}
      </Explained>
      {link.isPending && <Loading label="Asking the local Ollama for its models" />}
      {link.isError && <><ErrorState error={link.error} retry={() => link.mutate()} />
        <p className="section__note">If Ollama is not running, start it on this computer (for example <code>ollama serve</code>), then try again.</p></>}
      {connection && <ConnectionView connection={connection} modelKey={modelKey} onModel={setModel} disabled={running} />}
    </section>

    <section className="kb-panel" aria-labelledby="thinking-question">
      <h2 id="thinking-question">2. Choose a question</h2>
      {!overview.questions.length ? <Empty title="No questions" hint="The lesson’s question file is empty." /> : <>
        <Explained id="thinking.run.question">
          {control => <label className="kb-single-field">Question<select {...control} value={questionId} disabled={running}
            onChange={event => { setQuestion(event.target.value); setShown({}); }}>
            {overview.questions.map(item => <option key={item.id} value={item.id}>{item.text}</option>)}
          </select></label>}
        </Explained>
        {question && <dl className="thinking-question">
          <div><dt>Kind</dt><dd>{question.kind}</dd></div>
          <div><dt>Expected answer</dt><dd>{question.expected}</dd></div>
          <div><dt>How it is checked</dt><dd>{question.check.rule}</dd></div>
          <div><dt>Why it is here</dt><dd>{question.why}</dd></div>
        </dl>}
      </>}
    </section>

    <section className="kb-panel" aria-labelledby="thinking-run">
      <h2 id="thinking-run">3. Ask it both ways</h2>
      <p className="section__note">Both runs use the same settings: at most {overview.settings.max_new_tokens.toLocaleString("en-GB")} output
        tokens, a {overview.settings.num_ctx.toLocaleString("en-GB")}-token window and seed {overview.settings.seed}. Temperature,
        top-k and top-p are not sent, so Ollama uses the model’s own defaults. The only difference is Ollama’s <code>think</code> field.</p>
      <div className="kb-actions">
        <Explained action="thinking.run.with">
          {control => <button {...control} type="button" className="button button--primary" disabled={!!blocked || start.isPending}
            onClick={() => run(true)}>Run with thinking</button>}
        </Explained>
        <Explained action="thinking.run.without">
          {control => <button {...control} type="button" className="button" disabled={!!blocked || start.isPending}
            onClick={() => run(false)}>Run without thinking</button>}
        </Explained>
      </div>
      {blocked && <p className="section__note">{blocked}</p>}
      {start.isError && <ErrorState error={start.error} />}
      {job.isError && <ErrorState error={job.error} retry={() => void job.refetch()} />}
      {job.data && <LiveJob job={job.data} onStop={() => stop.mutate(job.data!.id)} stopping={stop.isPending} />}
      {stop.isError && <ErrorState error={stop.error} />}
    </section>

    <section className="kb-panel" aria-labelledby="thinking-compare">
      <h2 id="thinking-compare">4. Compare the two answers</h2>
      <p className="section__note">The latest saved run of this question each way{model ? ` with ${model.model}` : ""}. Choose another
        from the saved runs below. Each column shows the saved record, not a new run.</p>
      <div className="thinking-arms">
        {[{ think: true, id: onId, query: onRun }, { think: false, id: offId, query: offRun }].map(({ think, id, query }) =>
          id && query.isPending ? <Loading key={String(think)} label={`Opening the run ${armTitle(think).toLowerCase()}`} />
            : query.isError ? <ErrorState key={String(think)} error={query.error} retry={() => void query.refetch()} />
              : <ArmColumn key={String(think)} think={think} record={id ? query.data : undefined} settings={overview.settings} />)}
      </div>
      <Notice on={onRun.data} off={offRun.data} />
    </section>

    <section className="kb-panel" aria-labelledby="thinking-template">
      <h2 id="thinking-template">5. How the chat template switches thinking</h2>
      <TemplateView model={connection ? model : undefined} connected={!!connection} overview={overview}
        prompts={[onRun.data, offRun.data]} />
    </section>

    <section className="kb-panel" aria-labelledby="thinking-steps">
      <h2 id="thinking-steps">6. Can a small model learn to show its working?</h2>
      <p>Qwen was trained by its makers to write its thinking first. The lab’s own Tiny GPT can be trained here, in a few minutes,
        on addition problems written with the working before the answer, without it, and with dots in its place. Then it is asked
        problems it never saw, and the code checks both its working and its answers.</p>
      <p><Link to="/knowledge/thinking/steps">Open the worked-steps exercise</Link></p>
    </section>

    <SavedRuns runs={overview.runs} total={overview.runs_total} questions={overview.questions}
      onShow={item => setShown(old => ({ ...old, [item.think ? "on" : "off"]: item.id }))}
      onQuestion={setQuestion} onOlder={onOlder} loadingOlder={loadingOlder} />

    <section className="kb-panel" aria-labelledby="thinking-code">
      <h2 id="thinking-code">The code that does it</h2>
      <p className="section__note">How the lab times each piece of the reply, and how it finds the template lines that switch thinking.</p>
      <CodeExcerpt name="thinking_run" />
      <CodeExcerpt name="thinking_template" />
    </section>
  </div>;
}

function ConnectionView({ connection, modelKey, onModel, disabled }: { connection: Connection; modelKey: string; onModel: (key: string) => void; disabled: boolean }) {
  return <>
    <p className="kb-wrap">Ollama {connection.version} · <code>{connection.endpoint}</code></p>
    {!connection.local_only_attested && <OllamaLocalOnly
      check="Reload this page and press Connect to local Ollama again: this box is gone and the installed models are listed to choose from." />}
    {!connection.models.length ? <Empty title="No eligible installed models" hint="Install a local model from the Ollama terminal, then connect again." />
      : <Explained id="thinking.run.model">
        {control => <label className="kb-single-field">Installed Ollama model<select {...control} value={modelKey} disabled={disabled}
          onChange={event => onModel(event.target.value)}>
          <option value="">Choose an installed model</option>
          {connection.models.map(item => <option key={item.model + item.digest} value={`${item.model}@${item.digest}`}>
            {item.model}{item.thinking ? "" : " (no thinking capability)"}</option>)}
        </select></label>}
      </Explained>}
    {connection.listing_truncated && <p className="section__note">Only the first 32 installed models are listed.</p>}
  </>;
}

function LiveJob({ job, onStop, stopping }: { job: Job; onStop: () => void; stopping: boolean }) {
  const running = job.state === "running" || job.state === "stopping";
  return <div className="thinking-live" role="status" aria-live="polite">
    <p><strong>{armTitle(job.think)}</strong> · {job.state === "running" ? "running" : job.state === "stopping" ? "stopping"
      : job.state === "complete" ? "finished and saved" : job.state === "stopped" ? "stopped" : "failed"}
      {job.elapsed_ms != null && running && <> · {ms(job.elapsed_ms)} since the request was sent · {job.pieces} pieces</>}</p>
    {job.error && <ErrorState error={new ApiError({ status: 0, code: job.error.code, message: job.error.message, hint: job.error.hint })} />}
    {job.error?.code === "ollama_connection" && <p className="section__note">Ollama did not answer. Check that it is running on this computer.</p>}
    {running && <>
      {job.thinking && <pre className="thinking-text thinking-text--thinking thinking-text--live" tabIndex={0} aria-label="Thinking text so far">{job.thinking}</pre>}
      {job.content && <pre className="thinking-text thinking-text--live" tabIndex={0} aria-label="Answer text so far">{job.content}</pre>}
      <Explained action="thinking.run.stop">
        {control => <button {...control} type="button" className="button" disabled={stopping || job.state === "stopping"} onClick={onStop}>Stop this run</button>}
      </Explained>
    </>}
  </div>;
}

const verdictPhrase: Record<Verdict, string> = {
  right: "was right", wrong: "was wrong", unchecked: "could not be checked (its column says why)",
  cut_off: "was cut off at the output limit, so it was not checked",
};

function Notice({ on, off }: { on: RunRecord | undefined; off: RunRecord | undefined }) {
  if (!on?.reply.metrics || !off?.reply.metrics || !on.check || !off.check) return <p className="section__note">
    When both columns hold finished runs, a summary of the difference appears here.</p>;
  const [a, b] = [verdictOf(on), verdictOf(off)];
  const decided = (v: Verdict | null): v is "right" | "wrong" => v === "right" || v === "wrong";
  const verdict = decided(a) && decided(b)
    ? a === b ? (a === "right" ? "Both answers were right" : "Both answers were wrong")
      : a === "right" ? "Only the answer with thinking was right" : "Only the answer without thinking was right"
    : `The answer with thinking ${a ? verdictPhrase[a] : "was not checked"}; the answer without thinking ${b ? verdictPhrase[b] : "was not checked"}`;
  const [onCount, offCount] = [on.reply.metrics.eval_count, off.reply.metrics.eval_count];
  const extra = onCount == null || offCount == null ? null : onCount - offCount;
  const tokens = extra == null ? "Ollama did not report output counts for both runs"
    : `With thinking, Ollama counted ${extra === 0 ? "the same number of" : `${Math.abs(extra).toLocaleString("en-GB")} ${extra > 0 ? "more" : "fewer"}`} output tokens`;
  const [onFirst, offFirst] = [on.timing.first_answer_ms, off.timing.first_answer_ms];
  const missing = [onFirst == null && "with thinking", offFirst == null && "without thinking"].filter(Boolean).join(" or ");
  const first = missing ? `no answer piece arrived ${missing}, so there is no first-answer time to compare`
    : `the first answer piece arrived after ${ms(onFirst)} with thinking and ${ms(offFirst)} without`;
  const loaded = [on, off].filter(run => includedLoading(run.reply.metrics?.load_duration, run.timing.wall_ms))
    .map(run => `${armTitle(run.think)} included loading the model (Ollama reported ${ms((run.reply.metrics!.load_duration ?? 0) / 1e6)} of loading), so its times are not a fair comparison.`);
  return <p className="thinking-summary"><strong>In these two saved runs:</strong> {verdict}. {tokens}, and {first}.
    The lab’s times include any time Ollama spent loading the model. {loaded.join(" ")}
    One run each way is one sample: with sampling on, the same question can come out differently next time.</p>;
}

function TemplateView({ model, connected, overview, prompts }: { model: InstalledModel | undefined; connected: boolean;
  overview: Overview; prompts: (RunRecord | undefined)[] }) {
  const written = prompts.filter((record): record is RunRecord => !!record?.rendered_prompt);
  return <>
    <p>A chat model reads one stream of text. Ollama builds it from the messages using the model’s chat template, and turns the{" "}
      <code>think</code> field into text in that stream. Ollama does not return the text it built, so the lab writes it out from the
      template it checked (Qwen3’s, read from this computer’s Ollama).</p>
    {!connected ? <Empty title="Template not read yet" hint="Connect to the local model to read its chat template from Ollama’s /api/show." />
      : !model ? <Empty title="No model chosen" hint="Choose an installed model to see its template." />
        : !model.template_lines ? <Empty title="No template returned" hint="Ollama returned no template for this model, or one larger than the lab keeps (16 KiB)." />
          : <>
            <p className="section__note">{model.model} · template sha256 <code>{model.template_sha256 && shortId(model.template_sha256, "digest")}</code> ·
              {model.thinking ? " lists the thinking capability" : " does not list the thinking capability"}. Marked lines decide thinking.</p>
            <TemplateLines lines={model.template_lines} marks={overview.marks} />
            {!model.renders && <p className="note">The lab writes out the prompt only for the template it checked. This one is shown with its
              thinking lines marked, but the text it makes is not written out.</p>}
          </>}
    <h3>The text the template made</h3>
    {!written.length ? <p className="section__note">Run the question to see the text the lab writes out for each choice.</p>
      : <p className="section__note">The text the lab writes out from its copy of this template. Ollama does not return it; an
        equal prompt token count supports it but does not prove every character.</p>}
    {written.map(record => <div key={record.id}>
        <p><strong>{armTitle(record.think)}</strong> · Ollama read {record.reply.metrics?.prompt_eval_count?.toLocaleString("en-GB") ?? "an unreported number of"} prompt tokens
          (<code>prompt_eval_count</code>).</p>
        <pre className="thinking-text" tabIndex={0} aria-label={`${armTitle(record.think)}: rendered prompt`}>{record.rendered_prompt}</pre>
      </div>)}
    <p className="section__note">With thinking on, the template adds <code> /think</code> to the question and leaves the reply open; the
      model writes its own <code>&lt;think&gt;</code> section, which Ollama returns separately as <code>message.thinking</code>. With it
      off, the template adds <code> /no_think</code> and starts the reply with an empty <code>&lt;think&gt;</code> section, so the
      model’s first words are already past it. The Qwen3 technical report (section 4.3) describes both: the two switches, and an
      empty thinking section kept in replies trained without thinking.</p>
  </>;
}

function checkText(item: RunSummary) {
  if (item.state !== "complete") return item.state === "stopped" ? "Stopped" : "Failed";
  const verdict = item.done_reason === "length" ? "cut_off" : item.verdict ?? (item.right ? "right" : "wrong");
  return verdictTitle[verdict];
}

function SavedRuns({ runs, total, questions, onShow, onQuestion, onOlder, loadingOlder }: { runs: RunSummary[]; total: number;
  questions: Overview["questions"]; onShow: (run: RunSummary) => void; onQuestion: (id: string) => void;
  onOlder?: () => void; loadingOlder: boolean }) {
  const text = (id: string) => questions.find(item => item.id === id)?.text ?? id;
  return <section className="kb-panel" aria-labelledby="thinking-saved">
    <h2 id="thinking-saved">Saved runs</h2>
    <p className="section__note">A run is saved once any text has come back, even if it then fails or you stop it. A run that
      fails or is stopped before any text arrives is not saved.</p>
    {!runs.length ? <Empty title="No saved runs yet" hint="Each run that gets text back is saved with its exact request and reply, and listed here." /> : <>
      <p className="section__note">{runs.length < total ? `Showing the newest ${runs.length.toLocaleString("en-GB")} of ${total.toLocaleString("en-GB")} saved runs` : "Saved runs on this computer"}, newest
        first. Output tokens are Ollama’s count; times are the lab’s clock and include any time spent loading the model.</p>
      <div className="thinking-table">
        <table className="data-table teaching-table">
          <caption>Saved thinking runs</caption>
          <thead><tr><th scope="col">Question</th><th scope="col">Thinking</th><th scope="col">Model</th><th scope="col">Check</th>
            <th scope="col">Output tokens</th><th scope="col">First answer piece</th><th scope="col">Total time</th><th scope="col">Open</th></tr></thead>
          <tbody>{runs.map(item => <tr key={item.id}>
            <th scope="row">{text(item.question_id)}</th>
            <td>{item.think ? "On" : "Off"}</td>
            <td>{item.model}</td>
            <td>{checkText(item)}</td>
            <td>{item.eval_count?.toLocaleString("en-GB") ?? "Not reported"}</td>
            <td>{item.first_answer_ms == null ? "No answer piece" : ms(item.first_answer_ms)}</td>
            <td>{ms(item.wall_ms)}{includedLoading(item.load_duration, item.wall_ms) && " (included loading the model)"}</td>
            <td><button type="button" className="button button--small" data-no-explain="view"
              aria-label={`Show run ${shortId(item.id, "thinkingRun")} in the comparison`}
              onClick={() => { onQuestion(item.question_id); onShow(item); }}>Show</button></td>
          </tr>)}</tbody>
        </table>
      </div>
      {onOlder && <button type="button" className="button" data-no-explain="paging" disabled={loadingOlder} onClick={onOlder}>Show older runs</button>}
      {!onOlder && runs.length < total && <p className="section__note">Only the newest {runs.length.toLocaleString("en-GB")} runs are listed.</p>}
    </>}
  </section>;
}
