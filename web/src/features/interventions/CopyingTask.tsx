/**
 * Section 8 of "Swap one activation": the copying task (lab-asr.5 phase 4). The lab writes a
 * text whose second half can be predicted only from the first (`server/modellab/
 * interventions/copying.py`), makes a dataset and a character tokeniser of it, and links to
 * Train with them filled in. For a run trained on that text (read from the run's own record of
 * what it trained on), it fills section 2 with a pair it writes, and averages the residual and
 * heads maps over 50 written pairs, beside a linear probe of the changed letter at every site
 * with its control. Every number comes from the server's runs; the sentences come from
 * `copyingWords.ts`'s tested rules.
 */
import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Heatmap, type HeatMark } from "../../components/Heatmap";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  averageMovedSentence, averageWhereSentence, controlSentence, countSentence, LINEARLY_READABLE, placeName, readsButNotNeeded,
  notLearntSentence, readsSentence, readsWhereSentence, triesSentence,
} from "./copyingWords";
import {
  copyingQuery, hasAverage, isFinished, makeCopyingDataset, overviewQuery, trainAddress,
  type AverageResult, type AveragedTable, type CopyingRun, type Overview, type PairInput, type Pinned, type ProbeResult, useMapJob,
} from "./interventionsApi";
import { CHECK_NAMES } from "./PairChecks";
import { SHARE_SCALE, SYMBOLS } from "./PatchMaps";
import { asPrinted, beyondDomain, DO_NOT_ADD, three } from "./sentences";

const FORMS: Record<CopyingRun["form"], string> = { fixed: "Fixed length", varying: "Varying length" };
const FORM_WORDS: Record<CopyingRun["form"], string> = {
  fixed: "the fixed form (8 letters on every line)",
  varying: "the varying form (4 to 12 letters a line)",
};

function MakeDataset() {
  const [form, setForm] = useState<CopyingRun["form"]>("fixed");
  const [seed, setSeed] = useState("0");
  const make = useMutation({ mutationFn: () => makeCopyingDataset(form, Number(seed)) });
  const line = useRef<HTMLDivElement>(null);
  useEffect(() => { if (make.data) line.current?.focus(); }, [make.data]);
  const seedValue = Number(seed);
  const seedOk = /^\d{1,9}$/.test(seed) && Number.isSafeInteger(seedValue);
  const made = make.data;
  return <div className="intervene-part">
    <div className="intervene-fields">
      <Explained id="interventions.copying.form">{control => <label>Form<select {...control} value={form} onChange={event => setForm(event.target.value as CopyingRun["form"])}>
        {Object.entries(FORMS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
      </select></label>}</Explained>
      <Explained id="interventions.copying.seed">{control => <label>Seed<input {...control} type="text" inputMode="numeric" value={seed} onChange={event => setSeed(event.target.value.trim())} aria-invalid={!seedOk} /></label>}</Explained>
    </div>
    <div className="intervene-actions">
      <Explained action="interventions.copying.make">{control => <button {...control} type="button" className="button" disabled={!seedOk || make.isPending} onClick={() => make.mutate()}>Make the copying dataset</button>}</Explained>
      {!seedOk && <span className="intervene-caption">The seed is a whole number from 0 to 999,999,999.</span>}
    </div>
    <div aria-live="polite">{make.isPending && <Loading label="Writing the text, making the dataset and fitting its tokeniser" />}</div>
    {make.isError && <ErrorState error={make.error} retry={() => make.mutate()} />}
    {made && <div role="status" tabIndex={-1} ref={line} className="intervene-part">
      <p>{made.made ? "Made" : "Found again, already made with the same text:"} the dataset “{made.title}”, {formatBytes(made.bytes)}, with a character tokeniser of {made.vocab_size} tokens fitted on it. The last 10% of the text is held back for validation.</p>
      <p><Link className="button button--primary" to={trainAddress(made)}>Train on it</Link> <span className="intervene-caption">Opens Train with this dataset and tokeniser, seed {made.seed}, {formatCount(made.steps)} updates and a learning rate of {made.learning_rate} filled in; every other setting starts at Train’s default (the Tiny preset). The updates and learning rate are the lesson’s suggestion for this form.</span></p>
      {triesSentence(made.tries, made.stuck_loss) && <p>{triesSentence(made.tries, made.stuck_loss)} Whether a run learnt shows in its validation loss on Train, and in how many written pairs pass below.</p>}
    </div>}
  </div>;
}

function AverageStatus({ job, deadline }: { job: ReturnType<typeof useMapJob>; deadline: number }) {
  const stop = useExplained("interventions.copying.stop", "action");
  const line = useRef<HTMLDivElement>(null);
  const s = job.status;
  return <>
    {job.running && s && <div className="intervene-actions"><button type="button" className="button" data-action="interventions.copying.stop" aria-describedby={stop.help.describedId} disabled={s.state === "stopping"} onClick={() => {
      job.stop();
      line.current?.focus();
    }}>Stop</button><ControlHelp {...stop.help} /></div>}
    <div role="status" aria-live="polite" className="intervene-status" tabIndex={-1} ref={line}>
      {job.starting && !s && "Starting the average…"}
      {s && (s.state === "running" || s.state === "stopping") && <>
        {s.state === "stopping" ? "Stopping at the next check. Nothing will be kept. " : ""}
        {s.stage === "probe"
          ? `Training the probe and its control: ${formatCount(s.done)} of ${formatCount(s.total ?? 0)} steps`
          : s.total ? `${formatCount(s.done)} of ${formatCount(s.total)} patched runs over the written pairs` : s.stage} · {s.elapsed_seconds.toFixed(1)} s of at most {(s.deadline_seconds ?? deadline).toFixed(0)} s.
        {s.total ? <progress value={s.done} max={s.total} aria-label={s.stage === "probe" ? "Probe steps done" : "Patched runs done"} /> : null}
      </>}
      {s?.state === "stopped" && "Stopped. Nothing was kept."}
    </div>
    {s?.error && (s.state === "failed" || s.state === "timed_out") && <ErrorState error={new ApiError({ status: 409, ...s.error })} />}
    {job.error != null && <ErrorState error={job.error} retry={job.running ? job.retry : undefined} />}
  </>;
}

/** An averaged map: the mean drawn, the mean and the 10th to 90th percentile in its table. */
function AveragedMap({ table, title, what }: { table: AveragedTable; title: string; what: string }) {
  if (!table.mean || !table.p10 || !table.p90) return null;
  const mean = table.mean;
  const p10 = table.p10;
  const p90 = table.p90;
  const labels = table.kind === "resid" ? table.columns.map((label, position) => `${position} ${label}`) : table.columns;
  const id = `intervene-average-${table.kind}`;
  const { above, below } = beyondDomain(mean);
  const beyond = [...above.map(cell => ({ ...cell, symbol: SYMBOLS.above })), ...below.map(cell => ({ ...cell, symbol: SYMBOLS.below }))];
  const marks: HeatMark[] = beyond.map(cell => ({ row: cell.row, col: cell.col, symbol: cell.symbol, label: cell.symbol === SYMBOLS.above ? "above 1" : "below −1" }));
  const symbol = (r: number, c: number) => beyond.filter(cell => cell.row === r && cell.col === c).map(cell => ` ${cell.symbol}`).join("");
  return <section className="intervene-map" aria-labelledby={id}>
    <h4 id={id}>{title}</h4>
    <p>{what}</p>
    <div className="intervene-frame">
      <Heatmap values={asPrinted(mean)} rowLabels={table.rows} colLabels={labels} scale="diverging" onlyZeroNeutral domain={[-1, 1]}
        label={`${title}: the mean share of the clean answer restored`} formatValue={three}
        legendCaption={`mean ${SHARE_SCALE}`} marks={marks} />
    </div>
    {beyond.length > 0 && <p>{beyond.map(cell => `${cell.symbol} ${table.rows[cell.row]}, ${labels[cell.col]}: mean ${three(mean[cell.row]![cell.col]!)}`).join("; ")}. {SYMBOLS.above} marks a mean above 1 and {SYMBOLS.below} one below −1; the colour stops at the end of the scale.</p>}
    <details className="intervene-twin">
      <summary>The map as a table</summary>
      <TableScroll label={`${title}, every cell`}>
        <table className="data-table teaching-table">
          <caption>{title}: each cell is the mean restored share, then the 10th and 90th percentile over the usable pairs. {SYMBOLS.above} marks a mean above 1, {SYMBOLS.below} one below −1.</caption>
          <thead><tr><th scope="col">Row</th>{labels.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{table.rows.map((row, r) => <tr key={row}>
            <th scope="row">{row}</th>
            {mean[r]!.map((value, c) => <td key={c} className="intervene-num">{three(value)}{symbol(r, c)}<br /><span className="intervene-caption">{three(p10[r]![c]!)} to {three(p90[r]![c]!)}</span></td>)}
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </section>;
}

function ProbeMaps({ probe, mean, residual }: { probe: ProbeResult; mean: number[][] | null; residual: boolean }) {
  const labels = probe.position_labels.map((label, position) => `${position} ${label}`);
  const cells = readsButNotNeeded(probe, mean);
  return <div className="intervene-part">
    <p>A <GlossaryTerm term="Linear probe">linear probe</GlossaryTerm> is trained at every site of the residual stream to name the clean prompt’s changed letter, {placeName(probe.label_position, probe.position_labels)}, from that site’s vector. It is trained on the clean prompts of {formatCount(probe.train.pairs)} written pairs (seed {probe.train.seed}) and scored on {formatCount(probe.test.pairs)} others (seed {probe.test.seed}); no prompt is in both, nor in the 50 averaged pairs. {controlSentence(probe)}</p>
    <div className="intervene-pair">
      <section className="intervene-map" aria-labelledby="intervene-probe-heading">
        <h4 id="intervene-probe-heading">How well a probe reads the changed letter</h4>
        <div className="intervene-frame">
          <Heatmap values={probe.accuracy} rowLabels={probe.rows} colLabels={labels} scale="sequential" domain={[0, 1]}
            label="Held-out accuracy of a linear probe for the changed letter" formatValue={three}
            legendCaption={`share of the ${probe.test.pairs} test pairs whose letter the probe names; chance is ${three(probe.chance)}`} />
        </div>
      </section>
      <section className="intervene-map" aria-labelledby="intervene-control-heading">
        <h4 id="intervene-control-heading">The control: the same probe on shuffled labels</h4>
        <div className="intervene-frame">
          <Heatmap values={probe.control} rowLabels={probe.rows} colLabels={labels} scale="sequential" domain={[0, 1]}
            label="Held-out accuracy of the same probe trained on shuffled labels" formatValue={three}
            legendCaption={`share of the ${probe.test.pairs} test pairs named; chance is ${three(probe.chance)}`} />
        </div>
      </section>
    </div>
    <p>{LINEARLY_READABLE}</p>
    {cells.length ? <ul>{cells.map(cell => <li key={`${cell.row}-${cell.col}`}>{readsSentence(cell, probe, residual)}</li>)}</ul>
      : <p>{readsWhereSentence(probe)}{mean ? " At none of those sites does copying restore under 0.05 on average, so no cell is set beside the map." : ""}</p>}
    <details className="intervene-twin">
      <summary>Both probe maps as a table</summary>
      <TableScroll label="The probe and its control at every site">
        <table className="data-table teaching-table">
          <caption>At every site: the probe’s held-out accuracy, then its control’s (shuffled labels)</caption>
          <thead><tr><th scope="col">Row</th>{labels.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{probe.rows.map((row, r) => <tr key={row}>
            <th scope="row">{row}</th>
            {probe.accuracy[r]!.map((value, c) => <td key={c} className="intervene-num">{three(value)}<br /><span className="intervene-caption">{three(probe.control[r]![c]!)}</span></td>)}
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
    <p className="intervene-caption">{probe.steps} Adam steps at a learning rate of {probe.learning_rate}, probe seed {probe.probe_seed}; inputs standardised on the training pairs; {probe.seconds.toFixed(1)} s for the probe and its control.</p>
  </div>;
}

/** Which checks a written pair failed, in section 3's names, and its margin gap when it was measured. */
function refusedWords(pair: AverageResult["average"]["written"][number]): string {
  const failed = pair.failed.map(name => CHECK_NAMES[name] ?? name.replaceAll("_", " "));
  const words = failed.length ? `failed “${failed.join("”, “")}”` : "no check failed";
  return pair.gap === null ? words : `${words} (margin gap ${three(pair.gap)})`;
}

function AverageResultView({ result, run }: { result: AverageResult; run: CopyingRun }) {
  const { average, probe } = result;
  const refused = average.written.filter(pair => !pair.usable);
  const mean = average.resid.mean;
  return <div className="intervene-part">
    <h3>Over {average.pairs} written pairs</h3>
    <p>{countSentence(average)}</p>
    {average.usable < average.min_usable && <p className="note">{notLearntSentence(run, result.architecture.use_residual)}</p>}
    {refused.length > 0 && <details className="intervene-twin">
      <summary>The {refused.length} {refused.length === 1 ? "pair" : "pairs"} refused, and which check each failed (each prompt starts with a newline, not shown)</summary>
      <ul>{refused.map(pair => <li key={pair.clean}><q className="intervene-quote">{pair.clean.trimStart()}</q> and <q className="intervene-quote">{pair.corrupted.trimStart()}</q>: {refusedWords(pair)}</li>)}</ul>
    </details>}
    {mean && <>
      <AveragedMap table={average.resid} title="Residual stream, averaged"
        what="Each cell is the mean, over the usable pairs, of that pair’s restored share when the residual stream at that layer and position is copied from its clean run into its corrupted run. The positions mean the same in every pair." />
      <p>{averageWhereSentence(mean, average.resid.rows, average.position_labels, average.usable)}</p>
      {averageMovedSentence(mean, average.resid.rows, average.position_labels) && <p>{averageMovedSentence(mean, average.resid.rows, average.position_labels)}</p>}
      <AveragedMap table={average.heads} title="Heads, averaged"
        what="Each cell is the mean restored share when that head’s output is copied at every position." />
      <p>{DO_NOT_ADD} A mean over pairs can hide pairs that differ: the table gives the 10th and 90th percentile beside each mean.</p>
    </>}
    <ProbeMaps probe={probe} mean={mean} residual={result.architecture.use_residual} />
    <p className="intervene-caption">Run {result.source.run_id}, step {formatCount(result.source.step)}: {result.conditions.seconds.toFixed(1)} s with {result.conditions.threads} {result.conditions.threads === 1 ? "thread" : "threads"}, load average {result.conditions.load_before?.toFixed(1) ?? "not read"} before and {result.conditions.load_after?.toFixed(1) ?? "not read"} after.</p>
  </div>;
}

export function CopyingTask({ runId, pinned, overview, setPair, mapRunning }: {
  runId: string | undefined; pinned: Pinned | null; overview: Overview | undefined;
  setPair: (pair: PairInput) => void; mapRunning: boolean;
}) {
  const copying = useQuery({ ...copyingQuery(runId ?? ""), enabled: !!runId });
  const job = useMapJob();
  const client = useQueryClient();
  const ended = !!job.status && isFinished(job.status.state);
  // Section 5 reads from the overview whether a job is running: read it again when this one starts and ends.
  useEffect(() => { void client.invalidateQueries({ queryKey: overviewQuery.queryKey }); }, [ended, job.running, client]);
  const filled = useRef<HTMLParagraphElement>(null);
  const [wasFilled, setFilled] = useState(false);
  useEffect(() => { if (wasFilled) filled.current?.focus(); }, [wasFilled]);
  useEffect(() => { setFilled(false); job.reset(); }, [runId]); // eslint-disable-line react-hooks/exhaustive-deps
  const found = copying.data?.copying;
  const result = hasAverage(job.status?.result) ? job.status.result : null;
  const shown = result && result.source.run_id === runId ? result : null;
  const deadline = overview?.limits.average_deadline_seconds ?? 240;
  return <div className="intervene-part">
    <p>Each line of the <GlossaryTerm term="Copying task">copying task</GlossaryTerm>’s text is some different random letters, a bar, and the same letters again, so the second half can be predicted only from the first. In the fixed form every line has 8 letters; in the varying form 4 to 12, so the distance back to the letter to copy changes from line to line. The lab writes the text and the pairs, so a pair’s positions mean the same in every pair, and the checks still run on each one.</p>
    <h3>Make the dataset</h3>
    <MakeDataset />
    <h3>On the saved model chosen above</h3>
    {!runId ? <p>Choose a saved GPT in section 1 first.</p>
      : copying.isPending ? <Loading label="Reading what this run was trained on" />
      : copying.isError ? <ErrorState error={copying.error} retry={() => void copying.refetch()} />
      : !found ? <p>This run was not trained on the lab’s copying text (the lab reads what it trained on from the run’s own record), so the written pairs, the averages and the probe are not offered for it. Make the dataset above and train on it, or choose such a run in section 1.</p>
      : <>
        <p>This run was trained on {FORM_WORDS[found.form]}, seed {found.seed}, {formatCount(found.lines)} lines, as the run’s own record of what it trained on says; the lab checked the text against the one it writes.</p>
        <div className="intervene-actions">
          <Explained action="interventions.copying.check_pair">{control => <button {...control} type="button" className="button" onClick={() => {
            const pair = copying.data.pair;
            setPair({ clean: pair.clean, corrupted: pair.corrupted, clean_answer: pair.clean_answer, corrupted_answer: pair.corrupted_answer });
            setFilled(true);
          }}>Check a pair the lab writes</button>}</Explained>
          <Explained action="interventions.copying.average">{control => <button {...control} type="button" className="button button--primary" disabled={!pinned || job.running || mapRunning} onClick={() => { if (pinned) void job.startAverage(pinned); }}>Average over 50 pairs</button>}</Explained>
          {!pinned && <span className="intervene-caption">Checking the saved step first.</span>}
          {mapRunning && <span className="intervene-caption">A map is running; the lab runs one at a time.</span>}
        </div>
        {wasFilled && <p role="status" tabIndex={-1} ref={filled}>Section 2 now holds <q className="intervene-quote">{copying.data.pair.clean.trimStart()}</q> and <q className="intervene-quote">{copying.data.pair.corrupted.trimStart()}</q>, each after a newline (every line the model trained on follows one), the fourth letter changed, with the answers “{copying.data.pair.clean_answer}” and “{copying.data.pair.corrupted_answer}”. Press Check the pair there.</p>}
        <p>Averaging runs each written pair’s residual stream and heads maps, then trains the probe; it holds the lab’s one saved-model slot meanwhile and stops if it passes {deadline.toFixed(0)} seconds. Once it starts, a map above that was not saved can no longer be saved.</p>
        <AverageStatus job={job} deadline={deadline} />
        {shown && <AverageResultView result={shown} run={found} />}
      </>}
  </div>;
}
