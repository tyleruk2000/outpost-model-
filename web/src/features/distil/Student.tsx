/**
 * Sections 6 and 7: teach the student and score it once.
 *
 * Teach: the candidate settings with what development data said of each (the recorded choice
 * used the 70 development queries only), an honest time from the measured times with their
 * basis, a warning before a start that would pass the per-arm limit (Resume retrains that arm
 * from its seed and meets the same limit), Start, Stop and Resume (`/api/distil/students`).
 * Training sends nothing to Ollama.
 *
 * Score: how many times the authored test split has been read in this lab, a reason field for
 * a second read, the options, the stages while it scores, every refusal in the server's words,
 * and the person's own result beside the recorded one, saying what is the same and what is not.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { IntervalChart, type IntervalRow, rateRow } from "../../components/IntervalChart";
import { LineChart } from "../../components/LineChart";
import { PassRate } from "../../components/PassRate";
import { pairedWords } from "../../components/passRateWords";
import { Empty } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { type Candidate, distilKey, type Overview, type Rate, type Result, resumeStudent, scoreStudent, type SetRecord, startStudent, stopStudent,
  type StudentRecord, studentGoing } from "./distilApi";
import { RECORDED } from "./Recorded";
import { ARM_WORDS, keptCopiedLost, listWords, OF, overSeeds, planWords, readsWords, STUDENT_STATE_WORDS, timeRange, trainingEstimate } from "./distilWords";
import { ConfusionMatrix, CopiedLimit, KeptCopiedLostTable, OutsideTable, outsideOf } from "./Outcomes";
import { loadWords, RecordError, Refusal, Status, useFocusOn, when } from "./parts";

const minutes = (seconds: number) => `${formatCount(Math.round(seconds / 60))} minutes`;
const interval = (rate: Rate) => rate.shown && rate.low !== null && rate.high !== null ? { low: rate.low, high: rate.high, method: rate.method } : undefined;

export function TeachSection({ overview, set, student, onChoose }: { overview: Overview; set: SetRecord | null; student: StudentRecord | null; onChoose: (id: string) => void }) {
  const client = useQueryClient();
  const [candidateName, setCandidate] = useState(overview.chosen);
  const [seeds, setSeeds] = useState(String(overview.limits.seeds));
  const [arms, setArms] = useState<"hard" | "both">("both");
  const candidate = overview.candidates.find(entry => entry.name === candidateName) ?? overview.candidates[0]!;
  const [steps, setSteps] = useState(String(candidate.steps));
  const refresh = () => void client.invalidateQueries({ queryKey: distilKey });
  const start = useMutation({
    mutationFn: () => startStudent({ set_id: set!.id, candidate: candidate.name, steps: Number(steps), seeds: Number(seeds), arms }),
    onSuccess: record => { onChoose(record.id); refresh(); },
  });
  const stop = useMutation({ mutationFn: (id: string) => stopStudent(id), onSuccess: refresh });
  const resume = useMutation({ mutationFn: (id: string) => resumeStudent(id), onSuccess: refresh });
  const startFocus = useFocusOn(start.error);
  // After Start, focus moves to the new student's status once its record is read; after Stop or Resume, to the status or the refusal.
  const studentFocus = useFocusOn(stop.data ?? stop.error ?? resume.data ?? resume.error ?? (start.data && student?.id === start.data.id ? student.id : null));
  const armCount = Number(seeds) + (arms === "both" ? 1 : 0);
  const estimate = trainingEstimate(overview.estimates.training, overview.candidates, candidate, Number(steps), armCount, overview.limits);
  const development = RECORDED.development.candidates;

  return <div className="dl-stack">
    <p>
      The student is trained on the set’s training lines only. The setting below was chosen on the {RECORDED.dev_n} development queries ({RECORDED.development.rule}); the test queries played no part.
      Training runs on this computer’s processor and sends nothing to Ollama.
    </p>
    <TableScroll label="The candidate settings and what development data said of each">
      <table className="data-table teaching-table">
        <caption>The candidate settings as recorded on 28 December 2026: right of {RECORDED.dev_n} development queries at the last update, over three seeds</caption>
        <thead><tr><th scope="col">Setting</th><th scope="col">Development right (median)</th><th scope="col">Teacher’s held-back lines right</th><th scope="col">Seconds a seed</th></tr></thead>
        <tbody>{development.map(row => <tr key={row.name} aria-current={row.name === RECORDED.development.chosen ? "true" : undefined}>
          <th scope="row">{row.name}{row.name === RECORDED.development.chosen ? " (chosen)" : ""}</th>
          <td className="dl-num">{row.dev_right.join(", ")} ({row.median_dev_right})</td>
          <td className="dl-num">{row.held_right.join(", ")} of {row.held_n}</td>
          <td className="dl-num">{row.seconds.map(value => Math.round(value)).join(", ")} on {row.threads} threads</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>

    {!set ? <Empty title="No set chosen" hint="A student is trained on a set: write one in section 4 or choose one under Kept here." />
      : <>
        <div className="dl-fields">
          <Explained id="distil.student.candidate">
            {control => <label><span>Setting</span>
              <select {...control} value={candidate.name} onChange={event => {
                setCandidate(event.target.value);
                const next = overview.candidates.find(entry => entry.name === event.target.value);
                if (next) setSteps(String(next.steps));
              }}>{overview.candidates.map((entry: Candidate) => <option key={entry.name} value={entry.name}>{entry.name}</option>)}</select></label>}
          </Explained>
          <Explained id="distil.student.steps">
            {control => <label><span>Updates</span>
              <input {...control} type="number" min="1" max={overview.limits.steps} step="1" value={steps} onChange={event => setSteps(event.target.value)} /></label>}
          </Explained>
          <Explained id="distil.student.seeds">
            {control => <label><span>Seeds of hard labels</span>
              <input {...control} type="number" min="1" max={overview.limits.seeds} step="1" value={seeds} onChange={event => setSeeds(event.target.value)} /></label>}
          </Explained>
          <Explained id="distil.student.arms">
            {control => <label><span>Targets</span>
              <select {...control} value={arms} onChange={event => setArms(event.target.value as "hard" | "both")}>
                <option value="both">Hard labels and soft targets</option><option value="hard">Hard labels only</option>
              </select></label>}
          </Explained>
        </div>
        <TimeEstimate estimate={estimate} overview={overview} steps={Number(steps)} />
        <div className="dl-actions">
          <Explained action="distil.student.start">
            {control => <button type="button" className="button button--primary" {...control}
              disabled={start.isPending || !!overview.busy.student || set.state !== "complete"} onClick={() => start.mutate()}>
              {start.isPending ? "Starting…" : "Train the student"}</button>}
          </Explained>
          {overview.busy.student && <span className="dl-caption">A student is {overview.busy.student.kind === "evaluation" ? "being scored" : "training"} now; one at a time.</span>}
          {set.state !== "complete" && <span className="dl-caption">This set is {set.state}; a student is trained on a complete set.</span>}
        </div>
      </>}
    {start.error ? <Refusal ref={startFocus} error={start.error} /> : null}
    {student && <StudentProgress student={student} focusRef={studentFocus} error={stop.error ?? resume.error} pending={stop.isPending || resume.isPending}
      onStop={() => stop.mutate(student.id)} onResume={() => resume.mutate(student.id)} />}
  </div>;
}

function TimeEstimate({ estimate, overview, steps }: { estimate: ReturnType<typeof trainingEstimate>; overview: Overview; steps: number }) {
  const perArm = minutes(overview.limits.student_seconds);
  if (!estimate) return <p className="dl-caption">No training of this preset was measured here, so no time is given.</p>;
  return <div className="dl-summary">
    <p>Time, worked out from measured runs: {timeRange(estimate.low, estimate.high)} for each arm, {timeRange(estimate.jobLow, estimate.jobHigh)} for all {estimate.arms}.</p>
    <p className="dl-caption">Basis: {estimate.basis.map(time => `${time.candidate}, ${time.seconds.map(value => Math.round(value)).join(", ")} s on ${time.threads} threads at load ${time.load_1m.map(value => Math.round(value)).join(" to ")}`).join("; ")}. {overview.estimates.note}</p>
    {estimate.overArmLimit && <p className="dl-warn" role="note">
      The slowest of these measurements would pass the limit of {perArm} for one arm. An arm that reaches it is stopped and not kept, and Resume retrains that arm from its seed, so it would reach the limit again. By the slowest measurement, up to {formatCount(Math.floor(overview.limits.student_seconds / (estimate.high / steps)))} updates of this preset stay inside it.
    </p>}
    {!estimate.overArmLimit && estimate.overJobLimit && <p className="dl-warn" role="note">
      All the arms together may pass the job’s limit of {minutes(overview.limits.training_job_seconds)}; the arms finished by then are kept and Resume trains the rest.
    </p>}
  </div>;
}

function StudentProgress({ student, focusRef, error, pending, onStop, onResume }: { student: StudentRecord; focusRef: React.RefObject<HTMLDivElement | null>; error: unknown; pending: boolean; onStop: () => void; onResume: () => void }) {
  const progress = student.progress;
  const going = student.state === "queued" || student.state === "training" || student.state === "stopping";
  const resumable = student.state === "stopped" || student.state === "failed" || student.state === "left_running";
  const curve = progress?.curve ?? Object.values(student.arms).at(-1)?.curve ?? [];
  const run = student.runs.at(-1);
  return <div className="dl-part">
    <h3>Student {student.id}</h3>
    <Status ref={error ? undefined : focusRef}>
      <span>It is {STUDENT_STATE_WORDS[student.state] ?? student.state}: {planWords(student.plan)}, {formatCount(student.settings.steps)} updates each ({student.candidate}).</span>
      {going && progress?.arm && <span>Now {ARM_WORDS[progress.arm]}, seed {progress.seed}: update {formatCount(progress.step ?? 0)} of {formatCount(progress.steps ?? 0)}; {progress.done ?? 0} of {progress.of ?? student.plan.length} arms done.</span>}
      {going && progress?.steps ? <progress max={progress.steps} value={progress.step ?? 0} aria-label="Updates done in this arm" /> : null}
    </Status>
    <p className="dl-caption">Set {student.set_id}; {formatCount(student.rows.train)} training lines; started {when(student.created)}{run ? `; ${run.threads} threads, ${loadWords(run.load_start)} at the start` : ""}.</p>
    {student.state === "stopping" && <p className="dl-caption">Stopping between updates. The arm in progress is not kept.</p>}
    {(resumable || student.state === "stopping") && <p className="dl-caption">Resume trains the arms not yet finished. An arm cut short is not kept: it is trained again from its seed. In the lesson’s record, a student trained again from its seed at the same thread count came out the same to the last bit; at another thread count it may differ.</p>}
    {student.state === "left_running" && <p className="dl-caption">The lab stopped while this student trained. Finished arms are kept.</p>}
    {student.error && <RecordError error={student.error} />}
    <div className="dl-actions">
      {going && <Explained action="distil.student.stop">
        {control => <button type="button" className="button" {...control} disabled={pending || student.state === "stopping"} onClick={onStop}>Stop</button>}
      </Explained>}
      {resumable && <Explained action="distil.student.resume">
        {control => <button type="button" className="button" {...control} disabled={pending} onClick={onResume}>Resume</button>}
      </Explained>}
    </div>
    {error ? <Refusal ref={focusRef} error={error} /> : null}
    {curve.length > 1 && <>
      <LineChart xLabel="Update" yLabel="Right" height={200} series={[
        { name: `Development right, of ${curve[0]!.dev_n}`, points: curve.map(point => ({ x: point.step, y: point.dev_right })), dots: true },
        { name: `Teacher’s held-back lines right, of ${curve[0]!.held_n}`, points: curve.map(point => ({ x: point.step, y: point.held_right })), dots: true },
      ]} />
      <details className="dl-details">
        <summary>The same curve as a table</summary>
        <TableScroll label="Training curve">
          <table className="data-table teaching-table">
            <caption>Checks during training</caption>
            <thead><tr><th scope="col">Update</th><th scope="col">Loss</th><th scope="col">Development right</th><th scope="col">Held back right</th></tr></thead>
            <tbody>{curve.map(point => <tr key={point.step}><td className="dl-num">{point.step}</td><td className="dl-num">{point.loss === null ? "not yet" : point.loss.toFixed(3)}</td>
              <td className="dl-num">{point.dev_right} of {point.dev_n}</td><td className="dl-num">{point.held_right} of {point.held_n}</td></tr>)}</tbody>
          </table>
        </TableScroll>
      </details>
    </>}
  </div>;
}

// ---- section 7 ----

export function ScoreSection({ overview, student }: { overview: Overview; student: StudentRecord | null }) {
  const client = useQueryClient();
  const [general, setGeneral] = useState(false);
  const [reference, setReference] = useState(false);
  const [change, setChange] = useState("");
  const score = useMutation({
    mutationFn: (id: string) => scoreStudent(id, { include_teacher_general: general, include_small_reference: reference, ...(change.trim() ? { change: change.trim() } : {}) }),
    onSuccess: () => void client.invalidateQueries({ queryKey: distilKey }),
  });
  const focus = useFocusOn(score.data ?? score.error);
  const split = student?.test_split ?? overview.test_split;
  const evaluation = student?.evaluation;
  const scoring = evaluation?.state === "running";
  // The reads before this one: a scoring going now has already counted its own read.
  const reads = Math.max(0, (student?.test_reads?.length ?? 0) - (scoring ? 1 : 0));
  return <div className="dl-stack">
    <p>
      Scoring reads the {formatCount(split.test_n)} authored test queries once: the teacher labels them in this computer’s Ollama, and every model is scored on them.
      {" "}{readsWords(split.reads_in_this_lab, split.students)} {split.recorded_result_about}
    </p>
    <p className="dl-caption">{split.about}</p>
    {!split.readable && <p className="dl-warn">The lab cannot read its count of reads of the test split, so it will not read the test split again until the count is mended.</p>}
    {!student ? <Empty title="No student chosen" hint="Train a student in section 6, or choose one under Kept here." />
      : <>
        <div className="dl-fields">
          <Explained id="distil.score.general">
            {control => <label className="dl-check"><input {...control} type="checkbox" checked={general} onChange={event => setGeneral(event.target.checked)} />
              <span>Also send the general requests to the teacher</span></label>}
          </Explained>
          <Explained id="distil.score.reference">
            {control => <label className="dl-check"><input {...control} type="checkbox" checked={reference} onChange={event => setReference(event.target.checked)} />
              <span>Also score a smaller model</span></label>}
          </Explained>
          {reads > 0 && !scoring && <div className="dl-wide"><Explained id="distil.score.change">
            {control => <label><span>Why read the test split again</span>
              <textarea {...control} rows={2} maxLength={1000} value={change} onChange={event => setChange(event.target.value)} /></label>}
          </Explained></div>}
        </div>
        {reference && <p className="dl-caption">The smaller model is {overview.limits.reference}; it is scored only if it is in this computer’s Ollama.</p>}
        {reads > 0 && !scoring && <p className="dl-caption">This student was scored {reads === 1 ? "once" : reads === 2 ? "twice" : `${reads} times`} already. Each further read is counted; a result chosen after seeing earlier ones on the same queries says less than the first.</p>}
        <div className="dl-actions">
          <Explained action="distil.score.run">
            {control => <button type="button" className="button button--primary" {...control}
              disabled={score.isPending || studentGoing(student) || !!overview.busy.student} onClick={() => score.mutate(student.id)}>
              {score.isPending ? "Starting…" : "Score on the test split"}</button>}
          </Explained>
        </div>
        {score.error && <Refusal ref={focus} error={score.error} what="Scoring" />}
        {evaluation && <Status ref={score.error ? undefined : focus}>
          <span>Scoring {evaluation.state === "running" ? `is going: ${student.progress?.stage ?? "starting"}${student.progress?.of ? ` (${student.progress.done ?? 0} of ${student.progress.of})` : ""}` : evaluation.state === "complete" ? `ended ${when(evaluation.ended)}` : "failed"}.</span>
        </Status>}
        {evaluation?.error && <RecordError error={evaluation.error} />}
        {evaluation?.state === "failed" && student.result && <p className="dl-caption">The result below is the earlier scoring’s; the failed one is not kept as a result, but its read is counted.</p>}
        {student.result && <OwnResult student={student} />}
      </>}
  </div>;
}

/** A model's name in words: the recorded result's label for the same id, else the id; the teacher by the model this result used. */
const nameOf = (id: string, teacher: string) => id === "teacher" ? `Teacher ${teacher}` : RECORDED.models.find(entry => entry.id === id)?.label ?? id;

function OwnResult({ student }: { student: StudentRecord }) {
  const result = student.result!;
  const name = (id: string) => nameOf(id, result.teacher.model);
  const models = result.models;
  const seeds = result.gpt_hard_seeds.seeds;
  const rows: IntervalRow[] = Object.entries(models).flatMap(([id, entry]) => {
    const row = rateRow({ id, label: name(id), right: entry.test.overall.k, total: entry.test.overall.n, unit: "cases", of: OF, interval: interval(entry.test.overall) });
    return row ? [row] : [];
  });
  const sameTeacher = result.teacher.model === RECORDED.teacher.model && result.teacher.digest === RECORDED.teacher.digest;
  const sameVersion = result.teacher.version === RECORDED.teacher.version;
  const sameSetting = student.candidate === RECORDED.student.candidate.name && !student.steps_changed;
  const differences = [
    sameTeacher ? (sameVersion ? null : `Ollama’s version (${result.teacher.version ?? "not recorded"} here, ${RECORDED.teacher.version} recorded)`)
      : `the teacher (${result.teacher.model}${result.teacher.digest ? `, digest ${result.teacher.digest.slice(0, 8)}…` : ""} here; ${RECORDED.teacher.model}, digest ${RECORDED.teacher.digest.slice(0, 8)}… recorded)`,
    "the set, written by the teacher again with its own randomness",
    sameSetting ? null : `the student’s setting (${student.candidate}${student.steps_changed ? `, ${formatCount(student.settings.steps)} updates` : ""} here, ${RECORDED.student.candidate.name} recorded)`,
    seeds.length === RECORDED.seeds.length ? null : `the number of seeds (${seeds.length} here, ${RECORDED.seeds.length} recorded)`,
    "this computer and its load",
  ].filter((entry): entry is string => entry !== null);
  return <div className="dl-part">
    <h3>Your result</h3>
    <p className="dl-recorded-tag">This computer’s run, scored {when(result.made)} with {result.teacher.model}{result.teacher.version ? ` (Ollama ${result.teacher.version})` : ""}{result.change ? `; reason for this read: ${result.change}` : ""}.</p>
    <ul>
      {Object.entries(models).map(([id, entry]) => <li key={id}>{name(id)}: <PassRate right={entry.test.overall.k} total={entry.test.overall.n} unit="cases" of={OF} interval={interval(entry.test.overall)} />.</li>)}
      <li>{pairedWords(result.comparisons.teacher_minus_rule.verdict, { a: "the teacher", b: "the keyword rule", unit: "cases", of: OF })}</li>
      <li>GPT student against the keyword rule: {overSeeds(result.comparisons.gpt_hard_minus_rule, "the GPT student", "the keyword rule")}</li>
      {result.comparisons.soft_against_hard?.sentence ? <li>Soft targets against hard labels: {result.comparisons.soft_against_hard.sentence}{result.comparisons.soft_against_hard.note ? ` (${result.comparisons.soft_against_hard.note}.)` : ""}</li> : null}
    </ul>
    {result.reference_error && <RecordError error={result.reference_error} />}
    <IntervalChart rows={rows} domain="rate" valueLabel="Share right" caption={`Your student: right on ${result.test_n} test queries, each with its 95% interval`}
      source={`Student ${student.id}: its result.json (server/modellab/distil/experiment.py)`} />
    <div className="dl-summary">
      <p><strong>Beside the recorded result</strong> ({RECORDED.test_n} queries, recorded 28 December 2026): the teacher {RECORDED.models.find(entry => entry.id === "teacher")!.test.k}, the GPT student {RECORDED.seeds.map(seed => RECORDED.models.find(entry => entry.id === `gpt-hard-seed-${seed}`)!.test.k).join(", ")}.</p>
      <p>
        What is the same: the {result.test_n === RECORDED.test_n ? `${result.test_n} test queries` : "test queries' source (but not their number)"}, the keyword rule and the way each is scored.
        {" "}What is not: {listWords(differences)}.
        So the two are not one measurement repeated; a difference between them is not a finding about distillation.
      </p>
    </div>
    <OwnOutcomes result={result} />
    <p className="dl-caption">{result.about}</p>
  </div>;
}

/** This computer's result against the teacher: kept, lost and copied, beside the recorded run's same counts. */
export function ownOutcomeRows(result: Result) {
  const own = (id: string) => {
    const entry = result.models[id];
    return entry?.minus_teacher && entry.copied ? keptCopiedLost(entry.minus_teacher, entry.copied) : null;
  };
  const recorded = (id: string) => {
    const entry = RECORDED.models.find(model => model.id === id);
    const copied = RECORDED.copied_by_model[id];
    return entry?.minus_teacher && copied ? keptCopiedLost(entry.minus_teacher, copied) : null;
  };
  const median = result.gpt_hard_seeds.median_seed;
  return [
    { name: `The GPT student, hard labels (the median seed: ${median} here, ${RECORDED.median_hard_seed} recorded)`,
      here: own(`gpt-hard-seed-${median}`), recorded: recorded(`gpt-hard-seed-${RECORDED.median_hard_seed}`) },
    { name: "The word counter, hard labels", here: own("word-counts-hard"), recorded: recorded("word-counts-hard") },
    { name: "The keyword rule, which learnt nothing from the teacher", here: own("rule"), recorded: recorded("rule") },
  ];
}

function OwnOutcomes({ result }: { result: Result }) {
  const rows = ownOutcomeRows(result);
  const median = `gpt-hard-seed-${result.gpt_hard_seeds.median_seed}`;
  const teacher = result.models.teacher?.test.confusion;
  const student = result.models[median]?.test.confusion;
  const outside = [
    { name: `Teacher ${result.teacher.model}, this computer`, kinds: outsideOf(result.lost, "teacher") },
    { name: "The GPT student (median seed), this computer", kinds: outsideOf(result.lost, median) },
    { name: "The word counter, this computer", kinds: outsideOf(result.lost, "word-counts-hard") },
    { name: `Teacher ${RECORDED.teacher.model}, recorded`, kinds: RECORDED.lost.teacher ?? null },
    { name: "The GPT student (median seed), recorded", kinds: RECORDED.lost[`gpt-hard-seed-${RECORDED.median_hard_seed}`] ?? null },
    { name: "The word counter, recorded", kinds: RECORDED.lost["word-counts-hard"] ?? null },
  ];
  return <div className="dl-stack">
    <h4>What it kept, lost and copied of the teacher</h4>
    <p>Counted on the {formatCount(result.test_n)} test queries, overall only: which query a model got right is not shown, so nothing here can be used to choose a setting on the test queries.</p>
    <KeptCopiedLostTable rows={rows} hereLabel="This computer’s run" recordedLabel="Recorded, 28 December 2026"
      caption="Against the teacher, on the same test queries: this computer’s run beside the recorded one" />
    <CopiedLimit rule={rows[2]!.here} />
    {teacher && student ? <>
      <h4>Where each label went</h4>
      <ConfusionMatrix matrix={teacher} name={`Teacher ${result.teacher.model}`} caption={`Teacher ${result.teacher.model}, this computer’s run`} />
      <ConfusionMatrix matrix={student} name="The GPT student" caption={`The GPT student, hard labels, seed ${result.gpt_hard_seeds.median_seed} (the median), this computer’s run`} />
    </> : <p className="dl-caption">This result keeps no confusion matrix.</p>}
    <h4>What it lost outside the task</h4>
    <p>Strings that are not searches of the library: the right answer to each is other. A student can only give a label, by design, so it cannot say it does not know.</p>
    <OutsideTable rows={outside} caption="Labelled other outside the task, and how sure each model was: this computer’s run and the recorded one" />
  </div>;
}

