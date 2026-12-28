/**
 * Can a small model learn to show its working? The lab's own Tiny GPT trained on the
 * same addition problems written three ways (answer only, worked steps then answer, and
 * dots as long as the steps then answer), checked on problems it never saw. Trains only
 * when the person presses Train, on this computer's CPU; contacts nothing outside the lab.
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { formatCount, formatDate, formatLearningRate } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { countNumber } from "../../components/partNumbers";
import { LineChart } from "../../components/LineChart";
import { PassRate } from "../../components/PassRate";
import { rate } from "../../components/passRateStats";
import { formatRate, intervalNote } from "../../components/passRateWords";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { SummaryStrip } from "../../components/SummaryStrip";
import { TableScroll } from "../../components/TableScroll";
import { guideHref } from "../../content/guideSlugs";
import { type Answer, type Arm, type Form, FORMS, finals, readStepsJob, startSteps, stepsKey, stepsQuery,
  stepsRunQuery, type StepsJob, type StepsOverview, type StepsRecord, stopStepsJob } from "./stepsApi";
import "./thinking.css";

export const stepsGuide = guideHref("docs/concepts/thinking-models.md", "can-a-small-model-learn-to-show-its-working");
const NYE = "https://arxiv.org/abs/2112.00114";

export const FORM_TITLE: Record<Form, string> = { direct: "Answer only", steps: "Worked steps, then answer", filler: "Dots, then answer" };
const FORM_LINE: Record<Form, string> = {
  direct: "The question, then the answer straight away.",
  steps: "The question, the column addition written out (units first, then tens with the carry), then the answer.",
  filler: "The control: as many dots as the steps have characters, so the line is just as long but the middle holds no working. "
    + "Only the number of dots varies, from 14 to 16: one more when the units carry and one more when the sum reaches 100.",
};

/**
 * A share as a percentage to one decimal place, written with the shared number formatting:
 * 531 of 600 is 88.5%, as the chart beside it shows, not 88% (531 / 600 × 100 is 88.4999… in floating point).
 */
export const pct = (share: number) => `${formatCount(Math.round(share * 1000) / 10)}%`;

export function StepsLesson() {
  const overview = useQuery(stepsQuery());
  if (overview.isPending) return <Loading label="Opening the worked-steps exercise" />;
  if (overview.isError) return <ErrorState error={overview.error} retry={() => void overview.refetch()} />;
  return <Lesson overview={overview.data} />;
}

function Lesson({ overview }: { overview: StepsOverview }) {
  const client = useQueryClient();
  const [view, setView] = useState<"yours" | "recorded">(overview.runs.length || !overview.recorded ? "yours" : "recorded");
  const [chosen, setChosen] = useState("");
  const [jobId, setJob] = useState(overview.active?.id ?? "");
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const [focusResult, setFocusResult] = useState(false);
  const runId = chosen && overview.runs.some(r => r.id === chosen) ? chosen : overview.runs[0]?.id ?? "";
  const saved = useQuery(stepsRunQuery(runId));
  const job = useQuery({
    queryKey: ["thinking", "steps", "job", jobId], queryFn: () => readStepsJob(jobId), enabled: !!jobId,
    refetchInterval: query => query.state.data && !["running", "stopping"].includes(query.state.data.state) ? false : 700,
  });
  const finishedId = job.data && job.data.state === "complete" ? job.data.run_id : null;
  useEffect(() => {
    if (!finishedId) return;
    void client.invalidateQueries({ queryKey: stepsKey }).then(() => { setChosen(finishedId); setView("yours"); setFocusResult(true); });
  }, [client, finishedId]);
  // A finished run is shown at once and its heading takes focus before paint.
  useLayoutEffect(() => {
    if (!focusResult || !resultHeading.current) return;
    resultHeading.current.scrollIntoView({ block: "start" });
    resultHeading.current.focus();
    setFocusResult(false);
  }, [focusResult, saved.data]);

  const shown: StepsRecord | null | undefined = view === "recorded" ? overview.recorded : runId ? saved.data : null;
  return <div className="kb-stack thinking">
    <section className="kb-panel">
      <div className="kb-head"><h2>Can a small model learn to show its working?</h2>
        <span className="steps-links"><Link to="/knowledge/thinking">Thinking on and off</Link> · <Link to={stepsGuide}>Guide</Link></span></div>
      <p>On <Link to="/knowledge/thinking">Thinking on and off</Link>, a local Qwen model writes a
        {" "}<GlossaryTerm term="Thinking text">thinking section</GlossaryTerm> before its answer. Here is the follow-up, on a model
        small enough to train on this computer in a few minutes: the lab’s own Tiny GPT, the transformer written by hand that Train uses
        {" "}({formatCount(overview.settings.n_layer)} layers, width {formatCount(overview.settings.n_embd)}). It learns only from text, by
        predicting each next character. If that text shows the working before every answer, does the model learn to write the working
        too, and are its answers to new problems right more often?</p>
      <p>The task is adding two numbers from 10 to 99, because code can check every answer exactly. The lab trains three fresh models,
        one on each way of writing the same {formatCount(overview.trained_problems)} problems, and then asks each one{" "}
        {formatCount(overview.checked)} <GlossaryTerm term="Held-back problems">problems it never saw</GlossaryTerm>.</p>
    </section>

    <section className="kb-panel" aria-labelledby="steps-forms">
      <h2 id="steps-forms">1. One problem, written three ways</h2>
      <p className="section__note">What each model reads during training, shown for 47 + 38. Every line in its training text looks like this,
        with different numbers. The question and the answer are the same in all three; only the middle differs.</p>
      <ol className="steps-forms">{FORMS.map((form, i) => <li key={form} className="steps-form">
        <h3><span className={`steps-swatch steps-swatch--${i + 1}`} aria-hidden="true" />{FORM_TITLE[form]}</h3>
        <TrainingLine text={overview.examples[form]} form={form} />
        <p className="section__note">{FORM_LINE[form]}</p>
      </li>)}</ol>
      <p className="section__note">Writing the working before the answer is called a <GlossaryTerm term="Scratchpad">scratchpad</GlossaryTerm>.
        Every model gets the same <GlossaryTerm term="Token budget">token budget</GlossaryTerm>: the same number of training updates on
        batches of the same size, so each reads the same number of characters. A longer line means fewer problems in that budget.
        An update is one small change to the model’s numbers (its weights) after it reads one batch: 32 windows of 64 characters
        cut from its training text.</p>
    </section>

    <section className="kb-panel" aria-labelledby="steps-result">
      <div className="kb-head"><h2 id="steps-result" ref={resultHeading} tabIndex={-1}>2. What happened</h2>
        <div className="steps-views" role="group" aria-label="Which result to show">
          <button type="button" className="button button--small" aria-pressed={view === "yours"} data-no-explain="view"
            onClick={() => setView("yours")}>Your runs</button>
          <button type="button" className="button button--small" aria-pressed={view === "recorded"} data-no-explain="view"
            disabled={!overview.recorded} onClick={() => setView("recorded")}>Recorded on the lab’s Mac</button>
        </div></div>
      {view === "yours" && overview.runs.length > 1 && <RunChooser overview={overview} runId={runId} onChoose={setChosen} />}
      {view === "recorded" && !overview.recorded ? <Empty title="No recorded result is included" hint="Train it yourself below." />
        : view === "yours" && !runId ? <Empty title="You have not trained it yet"
          hint={`Train the three models below${overview.recorded ? ", or look at the result recorded on the lab’s Mac" : ""}.`} />
          : view === "yours" && saved.isPending ? <Loading label="Reading the saved run" />
            : view === "yours" && saved.isError ? <ErrorState error={saved.error} retry={() => void saved.refetch()} />
              : shown ? <Result record={shown} recorded={view === "recorded"} /> : null}
    </section>

    <TrainPanel overview={overview} job={job.data} jobError={job.error} onStarted={setJob} />

    <section className="kb-panel" aria-labelledby="steps-meaning">
      <h2 id="steps-meaning">4. What this shows, and what it does not</h2>
      <p>Training a model on text that includes the intermediate steps is an idea from research. Nye and others (2021),
        {" "}<a href={NYE}>“Show Your Work: Scratchpads for Intermediate Computation with Language Models”</a> (read 6 December 2026),
        fine-tuned language models of 2 million to 1 billion parameters on 1- to 8-digit addition, with and without the steps. They
        report that “beyond a critical model size” the models trained with the steps could do the addition, while those trained without
        “fail to do so even at the largest tested scale”; their smallest models did poorly either way.</p>
      <p>The lab’s version is far smaller: {shown?.arms[0] ? `a model of ${formatCount(shown.arms[0].parameters)} parameters` : "a model with the Tiny preset’s shape"},
        trained from nothing (theirs were first trained on web text), on 2-digit numbers only, and checked on 2-digit problems it did not
        see, not on longer ones. So it is the same idea at toy scale, not a repeat of the study.</p>
      <p>It is also not what happens inside Qwen’s thinking mode. Qwen was trained by its makers, on data and with methods this lab does not
        have and does not reproduce. What the two share is only the shape: text written before the
        answer, which the model then reads while it writes the answer. Here, the code can check whether the written steps are right and
        whether the answer follows from them; for Qwen’s thinking text, nothing can check that it is the real reason for the answer.</p>
    </section>

    <section className="kb-panel" aria-labelledby="steps-code">
      <h2 id="steps-code">The code that does it</h2>
      <p className="section__note">How a training line is written, how one model is trained and checked, and how a run trains every form.
        The training step, batches and schedule are the same functions a Train run uses.</p>
      <CodeExcerpt name="steps_text" />
      <CodeExcerpt name="steps_train" />
      <CodeExcerpt name="steps_run" />
    </section>
  </div>;
}

/** One training line, its middle marked: worked steps in the steps colour, dots muted. */
function TrainingLine({ text, form }: { text: string; form: Form }) {
  const line = text.replace(/\n$/, "");
  const colon = line.indexOf(": ") + 2;
  const so = line.lastIndexOf("so ");
  return <p className="steps-line"><code>
    <span className="steps-line__question">{line.slice(0, colon)}</span>
    {so > colon && <span className={`steps-line__middle steps-line__middle--${form}`}>{line.slice(colon, so)}</span>}
    <span className="steps-line__answer">{line.slice(so)}</span>
  </code></p>;
}

function RunChooser({ overview, runId, onChoose }: { overview: StepsOverview; runId: string; onChoose: (id: string) => void }) {
  return <div className="steps-views" role="group" aria-label="Your saved runs">
    {overview.runs.map(row => <button key={row.id} type="button" className="button button--small" aria-pressed={row.id === runId}
      data-no-explain="selection" onClick={() => onChoose(row.id)}>
      {formatDate(row.created_at)}, {formatCount(row.seeds.length)} seed{row.seeds.length === 1 ? "" : "s"}, {formatCount(row.steps)} updates
    </button>)}
  </div>;
}

function Result({ record, recorded }: { record: StepsRecord; recorded: boolean }) {
  const summary = finals(record);
  const checked = record.arms[0]?.final.checked ?? 0;
  const seeds = record.seeds.length;
  const range = (form: Form) => seeds <= 1 ? "one seed" : pct(summary[form].low) === pct(summary[form].high)
    ? `the same in all ${formatCount(seeds)} seeds` : `${pct(summary[form].low)} to ${pct(summary[form].high)} over ${formatCount(seeds)} seeds`;
  const seen = (form: Form) => record.arms.find(arm => arm.form === form);
  const threads = record.threads ? ` with ${formatCount(record.threads)} thread${record.threads === 1 ? "" : "s"}` : "";
  return <div className="kb-stack">
    <p className="section__note">{recorded
      ? `Recorded on ${record.recorded_at} on ${record.machine}, Python ${record.python}, PyTorch ${record.torch}, on the CPU${threads}, by scripts/record_steps_training.py: not on this computer unless it is that one.`
      : `Trained on this computer’s CPU${record.created_at ? ` on ${formatDate(record.created_at)}` : ""}${threads}, PyTorch ${record.torch}.`}
      {" "}The number of CPU threads changes the order in which numbers are added, so the same seed can give different numbers with another
      thread count, even on the same computer.
      {" "}Each model: {formatCount(record.steps)} updates of {formatCount(record.settings.batch_size)} windows of{" "}
      {formatCount(record.settings.block_size)} characters, learning rate {formatLearningRate(record.settings.learning_rate)}, the Train form’s Tiny settings.
      {" "}Training took {formatCount(Math.min(...record.arms.map(arm => Math.round(arm.train_seconds))))} to{" "}
      {formatCount(Math.max(...record.arms.map(arm => Math.round(arm.train_seconds))))} seconds per model{recorded ? " there" : " here"}, on the lab’s clock.</p>
    <SummaryStrip label="Share right on problems never trained on" items={FORMS.map(form => ({
      label: FORM_TITLE[form], value: pct(summary[form].mean),
      detail: `of ${formatCount(checked)} held-back sums right (${range(form)}); it read ${formatCount(seen(form)?.problems_seen ?? 0)} problems in training`,
    }))} />
    <PerSeed record={record} />
    <Curve record={record} />
    <WhatItWrote record={record} />
    <StepsCheck record={record} />
  </div>;
}

/** What one unit of these pass rates is. */
const PROBLEM = "problem";

/**
 * Where a seed's count lies outside another seed's interval for the same form, in words: the
 * interval is over the held-back problems for one trained model, and says nothing about
 * another training run. Null when no count of one form lies outside another's interval.
 */
export function outsideSentence(arms: readonly Arm[], form: Form): string | null {
  const mine = arms.filter(arm => arm.form === form);
  for (const arm of mine) {
    const found = rate(arm.final.right, arm.final.checked, "cases");
    if (!found.shown) continue;
    const share = (other: Arm) => other.final.right / other.final.checked;
    const outside = mine.filter(other => other !== arm && (share(other) < found.low! || share(other) > found.high!));
    if (!outside.length) continue;
    const seeds = outside.map(other => `seed ${other.seed} (${formatCount(other.final.right)})`);
    return `${FORM_TITLE[form]}: seed ${arm.seed} was right on ${formatCount(arm.final.right)} of ${formatCount(arm.final.checked)}, 95% interval ${formatRate(found.low!)} to ${formatRate(found.high!)}, and ${seeds.join(" and ")} ${outside.length === 1 ? "lies" : "lie"} outside it: an interval over these problems says nothing about another training run.`;
  }
  return null;
}

/** Each trained model's count on the held-back problems with its interval, one row per form and seed. */
function PerSeed({ record }: { record: StepsRecord }) {
  const outside = FORMS.map(form => outsideSentence(record.arms, form)).filter((line): line is string => line !== null);
  return <div>
    <TableScroll label="Right on the held-back problems, for each form and seed">
      <table className="data-table teaching-table">
        <caption>Right on the held-back problems, for each way of writing the text and each training seed</caption>
        <thead><tr><th scope="col">Way of writing</th><th scope="col">Seed</th><th scope="col">Right</th></tr></thead>
        <tbody>{FORMS.flatMap(form => record.arms.filter(arm => arm.form === form).map(arm => <tr key={`${form}-${arm.seed}`}>
          <th scope="row">{FORM_TITLE[form]}</th><td className="data-table__num">{arm.seed}</td>
          <td><PassRate right={arm.final.right} total={arm.final.checked} unit="cases" of={PROBLEM} brief /></td>
        </tr>))}</tbody>
      </table>
    </TableScroll>
    <p className="section__note">{intervalNote("cases", PROBLEM)} Each row is one trained model: its interval is over the problems, not over seeds.</p>
    {outside.map(line => <p key={line} className="section__note">{line}</p>)}
  </div>;
}

/** Share right on the held-back problems as training went on: each form's mean over the seeds. */
function Curve({ record }: { record: StepsRecord }) {
  const series = FORMS.map((form, i) => {
    const arms = record.arms.filter(arm => arm.form === form);
    const steps = arms[0]?.curve.map(point => point.step) ?? [];
    return { name: FORM_TITLE[form], colour: i + 1, dots: true, dash: form === "filler" ? "6 3" : undefined,
      points: steps.map((step, k) => ({ x: step, y: 100 * arms.reduce((sum, arm) => sum + (arm.curve[k]?.right ?? 0) / (arm.curve[k]?.checked || 1), 0) / arms.length })) };
  });
  return <figure className="steps-figure">
    <figcaption><strong>Share right as training went on.</strong> One line per way of writing the text; higher is better, and 0% means
      no sums right. Checked every {formatCount(record.arms[0]?.curve[1]?.step ?? 0)} updates on the same
      held-back problems{record.seeds.length > 1 ? `, the mean over ${formatCount(record.seeds.length)} seeds` : ""}. Measured, not drawn by hand.</figcaption>
    <LineChart series={series} xLabel="Training updates" yLabel="Share right (%)" height={220} />
  </figure>;
}

const verdict = (answer: Answer) => answer.right ? "right" : answer.answer == null ? "no answer" : "wrong";

/** The first held-back problems, and what each model wrote for them (seed 0). */
function WhatItWrote({ record }: { record: StepsRecord }) {
  const bySeed = (form: Form) => record.arms.find(arm => arm.form === form && arm.seed === record.seeds[0]);
  const rows = (bySeed("direct")?.answers ?? []).slice(0, 6);
  if (!rows.length) return null;
  return <div>
    <h3>What each model wrote</h3>
    <p className="section__note">The first {formatCount(rows.length)} held-back problems, seed {record.seeds[0]}. Each model was given the question
      and wrote the rest, one character at a time, always the most likely next character (<GlossaryTerm term="Greedy">greedy</GlossaryTerm>).</p>
    <TableScroll label="What each model wrote">
      <table className="data-table steps-table" aria-label="What each model wrote">
        <thead><tr><th scope="col">Problem</th>{FORMS.map(form => <th key={form} scope="col">{FORM_TITLE[form]}</th>)}</tr></thead>
        <tbody>{rows.map((row, k) => <tr key={`${row.a}+${row.b}`}>
          <th scope="row"><code>{row.a}+{row.b}</code> = {row.a + row.b}</th>
          {FORMS.map(form => {
            const answer = bySeed(form)?.answers[k];
            return <td key={form}>{answer ? <><code className="steps-out">{answer.text}</code>{" "}
              <span className={`steps-verdict steps-verdict--${verdict(answer).replace(" ", "-")}`}>{verdict(answer)}</span></> : "—"}</td>;
          })}
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}

/** For the steps model: did it write the steps, were they right, and did its answer follow from them? */
function StepsCheck({ record }: { record: StepsRecord }) {
  const arms = record.arms.filter((arm: Arm) => arm.form === "steps");
  if (!arms.length) return null;
  const sum = (key: "checked" | "wrote_steps" | "steps_right" | "agrees" | "right") => arms.reduce((s, arm) => s + arm.final[key], 0);
  const checked = sum("checked");
  const rows: [string, number, string][] = [
    ["Wrote working before the answer", sum("wrote_steps"), "It learned the format."],
    ["Working exactly right", sum("steps_right"), "Every digit and carry as column addition gives them."],
    ["Answer is the one its own working gives", sum("agrees"), "Right or wrong, the answer follows from what it wrote."],
    ["Answer right", sum("right"), "The sum checked by code."],
  ];
  return <div>
    <h3>Did it learn the working, or only how it looks?</h3>
    <p className="section__note">The steps model’s last check, {record.seeds.length > 1 ? `all ${formatCount(record.seeds.length)} seeds together, ` : ""}out of{" "}
      {formatCount(checked)} held-back problems. A model can learn to write lines that look like working with wrong digits in them;
      the code checks each line against the real column addition.</p>
    <TableScroll label="The steps model’s working, checked">
      <table className="data-table" aria-label="The steps model’s working, checked">
        <thead><tr><th scope="col">Check</th><th scope="col" className="data-table__num">Problems</th><th scope="col" className="data-table__num">Share</th><th scope="col">What it means</th></tr></thead>
        <tbody>{rows.map(([label, n, meaning]) => <tr key={label}><th scope="row">{label}</th>
          <td className="data-table__num">{formatCount(n)}</td><td className="data-table__num">{pct(checked ? n / checked : 0)}</td><td>{meaning}</td></tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}

function TrainPanel({ overview, job, jobError, onStarted }: { overview: StepsOverview; job?: StepsJob; jobError: Error | null;
  onStarted: (id: string) => void }) {
  const client = useQueryClient();
  const [seeds, setSeeds] = useState(1);
  const [updates, setUpdates] = useState(overview.step_choices.at(-1) ?? 4000);
  const start = useMutation({ mutationFn: startSteps, onSuccess: next => { client.setQueryData(["thinking", "steps", "job", next.id], next); onStarted(next.id); } });
  const stop = useMutation({ mutationFn: stopStepsJob, onSuccess: next => client.setQueryData(["thinking", "steps", "job", next.id], next) });
  const running = !!job && ["running", "stopping"].includes(job.state);
  return <section className="kb-panel" aria-labelledby="steps-train">
    <h2 id="steps-train">3. Train it yourself</h2>
    <p className="section__note">Trains three fresh models for each seed, one after another, on this computer’s CPU. Nothing is downloaded and
      nothing leaves the computer. While it trains, the knowledge-base lab is busy: its other work, such as a thinking run, is refused until this finishes or you stop it. Only the results are saved, not the models.</p>
    <div className="steps-settings">
      <Explained id="thinking.steps.seeds">
        {control => <label className="field"><span className="field__label">Seeds</span>
          <select {...control} value={seeds} disabled={running} onChange={event => setSeeds(Number(event.target.value))}>
            {Array.from({ length: overview.max_seeds }, (_, i) => <option key={i} value={i + 1}>{countNumber(i)}</option>)}
          </select></label>}
      </Explained>
      <Explained id="thinking.steps.updates">
        {control => <label className="field"><span className="field__label">Updates per model</span>
          <select {...control} value={updates} disabled={running} onChange={event => setUpdates(Number(event.target.value))}>
            {overview.step_choices.map(n => <option key={n} value={n}>{formatCount(n)}</option>)}
          </select></label>}
      </Explained>
    </div>
    <div className="steps-actions">
      <Explained action="thinking.steps.train">
        {control => <button {...control} type="button" className="button button--primary" disabled={running || start.isPending}
          onClick={() => start.mutate({ seeds, steps: updates })}>Train the three models</button>}
      </Explained>
      {running && job && <Explained action="thinking.steps.stop">
        {control => <button {...control} type="button" className="button" disabled={job.state === "stopping" || stop.isPending}
          onClick={() => stop.mutate(job.id)}>Stop training</button>}
      </Explained>}
    </div>
    {start.isError && <ErrorState error={start.error} />}
    {stop.isError && <ErrorState error={stop.error} />}
    {jobError && <ErrorState error={jobError} />}
    {job && <Progress job={job} />}
  </section>;
}

function Progress({ job }: { job: StepsJob }) {
  const last = job.curve.at(-1);
  const running = ["running", "stopping"].includes(job.state);
  return <div className="steps-progress" role="status" aria-live="polite">
    {running ? <p><strong>Training model {formatCount(job.arm + 1)} of {formatCount(job.arms)}:</strong> {FORM_TITLE[job.form]}, seed {job.seed}
      {last ? `, update ${formatCount(last.step)} of ${formatCount(job.steps)}: ${formatCount(last.right)} of ${formatCount(last.checked)} held-back sums right` : ", starting"}.
      {job.state === "stopping" ? " Stopping at the next update." : ""}</p>
      : job.state === "complete" ? <p>Finished. The result is shown above.</p>
        : job.state === "stopped" ? <p>Stopped. A stopped run is not saved.</p>
          : <p>{job.error?.message ?? "The training could not finish."} {job.error?.hint}</p>}
    {job.done.length > 0 && <ul className="steps-done">{job.done.map(d => <li key={`${d.form}-${d.seed}`}>
      {FORM_TITLE[d.form]}, seed {d.seed}: {formatCount(d.right)} of {formatCount(d.checked)} right</li>)}</ul>}
  </div>;
}
