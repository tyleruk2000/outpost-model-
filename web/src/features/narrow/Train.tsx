/**
 * Section 6: train the GPT. A run's settings (a candidate, updates, seeds, splits), Start and
 * Stop, the run's progress read again while it trains, and its curve: loss, and the development
 * cases right held to the list and free, at every check, against the rule's development rate.
 * The runs kept here are listed as links, so choosing one only changes the address.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { LineChart } from "../../components/LineChart";
import { Empty } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { type CurvePoint, going, type LinesFrom, narrowKey, type Overview, type RunListed, type RunRecord, startRun, stopRun } from "./narrowApi";
import { loadWords, RecordError, Refusal, seconds, Status, useFocusOn, when } from "./parts";
import { RECORDED } from "./Recorded";

const STATE_WORDS: Record<string, string> = { queued: "waiting to start", training: "training", stopping: "stopping", complete: "complete",
  stopped: "stopped", failed: "failed", left_running: "ended by a restart of the lab" };
const SPLIT_CHOICES = { both: ["new", "known"], new: ["new"], known: ["known"] } as const;
type SplitChoice = keyof typeof SPLIT_CHOICES;

export function TrainSection({ overview, runs, run, runSlot, onChoose }: { overview: Overview; runs: RunListed[]; run: RunRecord | null; runSlot?: ReactNode; onChoose: (id: string | null) => void }) {
  const client = useQueryClient();
  const frozenName = overview.frozen?.candidate.name ?? overview.candidates[0]?.name ?? "";
  const [candidate, setCandidate] = useState(frozenName);
  const chosen = overview.candidates.find(entry => entry.name === candidate) ?? overview.candidates[0];
  const [steps, setSteps] = useState(String(chosen?.steps ?? ""));
  const [seeds, setSeeds] = useState(String(overview.limits.max_seeds));
  const [splits, setSplits] = useState<SplitChoice>("both");
  const start = useMutation({
    mutationFn: () => startRun({ candidate, steps: Number(steps), seeds: Number(seeds), splits: [...SPLIT_CHOICES[splits]] }),
    onSuccess: record => { onChoose(record.id); void client.invalidateQueries({ queryKey: narrowKey }); },
  });
  const stop = useMutation({ mutationFn: (id: string) => stopRun(id), onSuccess: () => void client.invalidateQueries({ queryKey: narrowKey }) });
  const startFocus = useFocusOn(start.error);
  // Focus the new run's status once it is drawn (its record is read after the start), not before.
  const runFocus = useFocusOn((start.data && run?.id === start.data.id ? start.data : null) ?? stop.data ?? stop.error);
  return <div className="nm-stack">
    <p>The GPT is the lab’s Tiny model, {formatCount(RECORDED.trained["new-0"]?.parameters ?? 107008)} parameters, trained from nothing on this computer’s processor. Each line is a slip, “&gt;”, then the answer; the loss counts only the answer’s letters and the full stop, so the model is taught to answer, not to write slips.</p>
    <p>A falling loss is not a better corrector. What counts is the development cases right against the rule’s, at each check every 250 updates.</p>
    {overview.frozen && <p className="nm-caption">The frozen setting is {overview.frozen.candidate.name}, chosen on the development cases before the test was read.</p>}
    <div className="nm-fields">
      <Explained id="narrow.train.candidate">
        {control => <label><span>Setting</span>
          <select {...control} value={candidate} onChange={event => {
            setCandidate(event.target.value);
            const next = overview.candidates.find(entry => entry.name === event.target.value);
            if (next) setSteps(String(next.steps));
          }}>{overview.candidates.map(entry => <option key={entry.name} value={entry.name}>{entry.name}</option>)}</select></label>}
      </Explained>
      <Explained id="narrow.train.steps">
        {control => <label><span>Updates</span>
          <input {...control} type="number" min="1" max={overview.limits.max_steps} step="1" value={steps} onChange={event => setSteps(event.target.value)} /></label>}
      </Explained>
      <Explained id="narrow.train.seeds">
        {control => <label><span>Seeds</span>
          <input {...control} type="number" min="1" max={overview.limits.max_seeds} step="1" value={seeds} onChange={event => setSeeds(event.target.value)} /></label>}
      </Explained>
      <Explained id="narrow.train.splits">
        {control => <label><span>Splits</span>
          <select {...control} value={splits} onChange={event => setSplits(event.target.value as SplitChoice)}>
            <option value="both">New words and known words</option><option value="new">New words</option><option value="known">Known words</option>
          </select></label>}
      </Explained>
    </div>
    <TimeWords candidate={candidate} seeds={Number(seeds)} splits={SPLIT_CHOICES[splits].length} recordedSteps={chosen?.steps ?? null} steps={Number(steps)} />
    <div className="nm-actions">
      <Explained action="narrow.train.start">
        {control => <button type="button" className="button button--primary" {...control} disabled={start.isPending || !!overview.busy}
          onClick={() => start.mutate()}>{start.isPending ? "Starting…" : "Train"}</button>}
      </Explained>
      {overview.busy && <span className="nm-caption">A run is {overview.busy.kind} now; one at a time.</span>}
    </div>
    {start.error ? <Refusal ref={startFocus} error={start.error} /> : null}
    {runSlot ?? (run ? <RunProgress run={run} focusRef={runFocus} error={stop.error} pending={stop.isPending} onStop={() => stop.mutate(run.id)} />
      : <Empty title="No run yet" hint="Train one above. The recorded run is in What was measured." />)}
    {runs.length > 0 && <RunLinks runs={runs} current={run?.id ?? null} />}
  </div>;
}

/** The recorded times for this candidate, from the development record: a measurement, not a promise. */
function TimeWords({ candidate, seeds: count, splits, recordedSteps, steps }: { candidate: string; seeds: number; splits: number; recordedSteps: number | null; steps: number }) {
  const measured = RECORDED.development?.[candidate];
  if (!measured || measured.length === 0) return <p className="nm-caption">No time was recorded for this setting, so none is given.</p>;
  const low = Math.min(...measured.map(entry => entry.seconds));
  const high = Math.max(...measured.map(entry => entry.seconds));
  const loads = measured.map(entry => entry.load_1m).filter((value): value is number => value !== null);
  const models = (Number.isFinite(count) ? count : 0) * splits;
  return <div className="nm-summary">
    <p>Recorded for {candidate}{recordedSteps ? ` at ${formatCount(recordedSteps)} updates` : ""}: {seconds(low)} to {seconds(high)} a seed, checks included, so about {Math.round(models * low / 60)} to {Math.round(models * high / 60)} minutes for {models} models.</p>
    {recordedSteps && Number.isFinite(steps) && steps > 0 && steps !== recordedSteps
      ? <p className="nm-caption">These times are for {formatCount(recordedSteps)} updates a seed; this plan’s {formatCount(steps)} will take a different time, not worked out here.</p> : null}
    <p className="nm-caption">Measured on the owner’s Mac with other work running{loads.length ? `, load average ${Math.round(Math.min(...loads))} to ${Math.round(Math.max(...loads))} on 12 cores` : ""}. Another computer, or this one when quiet, will give other times.</p>
  </div>;
}

/** Which training lines a run was trained on, said only when they are not today's (lab-jr5). */
export function linesFromWords(from: LinesFrom | undefined): string | null {
  if (from === "before") return "Trained on the lines of 28 December 2026, before every word of a query the test scores was left out of them; its counts are its own, from those lines.";
  if (from === "other") return "Trained on lines this lab no longer makes; its counted corrector is made from today’s lines.";
  return null;
}

const counted = (n: number, one: string, many: string) => `${formatCount(n)} ${n === 1 ? one : many}`;

const readWords = (reads: number) => reads === 0 ? "test not read" : reads === 1 ? "test read once" : reads === 2 ? "test read twice" : `test read ${formatCount(reads)} times`;

function RunLinks({ runs, current }: { runs: RunListed[]; current: string | null }) {
  const [search] = useSearchParams();
  const to = (id: string) => { const params = new URLSearchParams(search); params.set("run", id); return `/narrow?${params}`; };
  return <div className="nm-part">
    <h3>Runs kept here</h3>
    <ul className="nm-list">{runs.map(entry => <li key={entry.id} className="nm-item">
      <Link to={to(entry.id)} aria-current={entry.id === current ? "true" : undefined}>{entry.id}</Link>
      <span className="nm-caption">{entry.damaged ? "damaged: it cannot be read" : `${entry.candidate}, ${STATE_WORDS[entry.state ?? ""] ?? entry.state}, ${counted(entry.trained?.length ?? 0, "model", "models")} trained, ${readWords(entry.test_reads ?? 0)}${entry.lines_from === "before" ? ", earlier lines" : ""}`}</span>
    </li>)}</ul>
    <p className="nm-caption">Delete a run in <Link to="/storage">Storage</Link>; resetting the lab’s data clears them all.</p>
  </div>;
}

function RunProgress({ run, focusRef, error, pending, onStop }: { run: RunRecord; focusRef: React.RefObject<HTMLDivElement | null>; error: unknown; pending: boolean; onStop: () => void }) {
  const progress = run.progress;
  const live = going(run.state);
  const last = Object.values(run.trained).at(-1);
  const curve: CurvePoint[] = (live ? progress?.curve : undefined) ?? last?.curve ?? [];
  const n = curve.find(point => point.dev_n)?.dev_n;
  const rule = RECORDED.dev.arms.rule;
  return <div className="nm-part">
    <h3>Run {run.id}</h3>
    <Status ref={error ? undefined : focusRef}>
      <span>It is {STATE_WORDS[run.state] ?? run.state}: {run.candidate}, {formatCount(Number(run.settings.steps))} updates a seed, seeds {run.seeds.join(", ")}, {run.splits.map(split => `${split} words`).join(" and ")}.</span>
      {live && progress?.split && <span>Now {progress.split} words, seed {progress.seed}: update {formatCount(progress.step ?? 0)} of {formatCount(progress.steps ?? 0)}; {progress.done ?? 0} of {progress.of ?? 0} models done.</span>}
      {live && progress?.steps ? <progress max={progress.steps} value={progress.step ?? 0} aria-label="Updates done for this seed" /> : null}
    </Status>
    <p className="nm-caption">Started {when(run.created)}; {run.conditions.threads} threads, {loadWords(run.conditions.load_start)} at the start{run.conditions.others.length ? `; ${run.conditions.others.join("; ")}` : ""}.</p>
    {linesFromWords(run.lines_from) && <p className="nm-caption">{linesFromWords(run.lines_from)}</p>}
    {run.state === "stopping" && <p className="nm-caption">Stopping between updates.</p>}
    {run.state === "left_running" && <p className="nm-caption">The lab stopped while this run trained. Finished seeds are kept.</p>}
    {Object.keys(run.stopped).length > 0 && <p className="nm-caption">Stopped before the end, kept as stopped and not scored: {Object.keys(run.stopped).join(", ")}.</p>}
    {run.error && <RecordError error={run.error} />}
    <div className="nm-actions">
      {live && <Explained action="narrow.train.stop">
        {control => <button type="button" className="button" {...control} disabled={pending || run.state === "stopping"} onClick={onStop}>Stop</button>}
      </Explained>}
    </div>
    {error ? <Refusal ref={focusRef} error={error} /> : null}
    {curve.length > 1 && n ? <>
      <LineChart xLabel="Update" yLabel={`Development cases right, of ${n}`} height={200}
        references={rule ? [{ y: rule.k, label: `The rule, ${rule.k} of ${rule.n}` }] : []}
        series={[
          { name: "GPT held to the list", points: curve.filter(point => point.dev_held !== undefined).map(point => ({ x: point.step, y: point.dev_held! })), dots: true },
          { name: "GPT free", points: curve.filter(point => point.dev_free !== undefined).map(point => ({ x: point.step, y: point.dev_free! })), dots: true },
        ]} />
      <LineChart xLabel="Update" yLabel="Loss" height={160}
        series={[{ name: "Loss on the answer", points: curve.filter(point => point.loss !== null).map(point => ({ x: point.step, y: point.loss! })), dots: true }]} />
      <details className="nm-details">
        <summary>The same curves as a table</summary>
        <TableScroll label="Checks during training">
          <table className="data-table teaching-table">
            <caption>Checks during training{last && !live ? " (the last model trained)" : ""}</caption>
            <thead><tr><th scope="col">Update</th><th scope="col">Loss</th><th scope="col">Held to the list, right</th><th scope="col">Free, right</th><th scope="col">Seconds</th></tr></thead>
            <tbody>{curve.map(point => <tr key={point.step}><td className="nm-num">{formatCount(point.step)}</td><td className="nm-num">{point.loss === null ? "not yet" : point.loss.toFixed(3)}</td>
              <td className="nm-num">{point.dev_held ?? "not checked"}</td><td className="nm-num">{point.dev_free ?? "not checked"}</td><td className="nm-num">{seconds(point.seconds)}</td></tr>)}</tbody>
          </table>
        </TableScroll>
      </details>
    </> : null}
    {Object.keys(run.trained).length > 0 && <TableScroll label="Models trained in this run">
      <table className="data-table teaching-table">
        <caption>Models trained in this run</caption>
        <thead><tr><th scope="col">Split and seed</th><th scope="col">Updates</th><th scope="col">Time</th><th scope="col">Load at start and end</th></tr></thead>
        <tbody>{Object.entries(run.trained).map(([name, seed]) => <tr key={name}><th scope="row">{name}</th><td className="nm-num">{formatCount(seed.steps_done)}</td>
          <td className="nm-num">{seconds(seed.seconds)} on {seed.threads} threads</td><td>{loadWords(seed.load_before)}; {loadWords(seed.load_after)}</td></tr>)}</tbody>
      </table>
    </TableScroll>}
  </div>;
}
