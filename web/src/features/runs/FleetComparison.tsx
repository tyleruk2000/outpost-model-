/**
 * Runs made here beside runs this lab sent to other machines (`/runs/compare?ids=` with
 * `m:<machine>:<run>` entries; the design's "Honest comparison across unlike hardware").
 *
 * Everything comes from `GET /api/fleet/compare`, which reads this lab's runs and the
 * copies it keeps of remote runs, and never asks a machine: a remote value is that
 * machine's claim as last fetched, and says so with the time. A local run's losses also
 * come from its own `/losses`, kept live as a comparison of local runs keeps them.
 *
 * Every sentence is about the runs on screen: what was checked equal (the settings
 * named, the seed among them, and the recorded hashes of the text and the tokeniser),
 * whether the losses at the steps both recorded are identical or from which step and by
 * how much they differ, each run's own speed and training-step time with the steps left
 * out, and the environment each recorded, side by side. When the runs are not like for
 * like (different settings or data, a run still training, a copy damaged, rewritten,
 * capped or incomplete, no environment or hardware record), the page says which and does
 * not compare their speed. It never ranks machines: no "faster", no ranking across
 * kinds of memory.
 *
 * Saved-model comparison and training by hand are absent: they read each run's weights
 * in this lab, and a remote run's weights stay on its machine.
 */

import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { api, ApiError } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { LabEvent, RunLosses, SettingField } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { machinesQuery } from "../fleet/api";
import { when } from "../fleet/MachineCard";
import { guideHref } from "../../content/guideSlugs";
import { kindsQuery } from "../../api/trainQueries";
import {
  type CompareEntry, type ComparedRun, comparedHref, comparedLabel, type FleetComparison as Comparison,
  readComparison, reasonWords,
} from "./compare";
import { formatSetting, LossChart, SampleSet, Section, useRunLosses } from "./compareParts";
import { formatLoss } from "../../api/runQueries";
import { RunStatusWord } from "./RunStatusWord";
import { shortId } from "../../components/recordNames";

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
const threeFigures = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3 });
const GLOSSARY = "docs/glossary.md";
const TYPING_PAUSE_MS = 400;
const TIME_TO_LOSS = guideHref(GLOSSARY, "training-step-time-to-a-loss-training-step-time-to-reach-a-loss");
const WARM_UP = guideHref(GLOSSARY, "warm-up-first-steps-of-a-run-after-warm-up");

function comparisonQuery(entries: CompareEntry[], target: number | null) {
  const ids = entries.map((entry) => entry.key).join(",");
  return {
    queryKey: ["fleet", "compare", ids, target] as const,
    queryFn: async ({ signal }: { signal?: AbortSignal }) => {
      const query = new URLSearchParams({ ids });
      if (target !== null) query.set("target", String(target));
      const answer = readComparison(await api.get<unknown>(`/api/fleet/compare?${query}`, { signal }));
      if (answer === null) throw new Error("The lab's answer about these runs could not be read.");
      return answer;
    },
  };
}

/** A typed target: a number above 0, or null for the default. */
function targetFrom(text: string): number | null {
  if (text.trim() === "") return null;
  const value = Number(text);
  return Number.isFinite(value) && value > 0 && value <= 1e6 ? value : null;
}

/** "reported by <machine> at <time>" for a value a machine reported; nothing for this lab's own. */
function Reported({ run }: { run: ComparedRun }) {
  if (!run.machine) return null;
  const heard = when(run.machine.heard_at);
  return <span className="data-table__meta">{heard ? `reported by ${run.machine.name} at ${heard}` : `reported by ${run.machine.name}; nothing fetched yet`}</span>;
}

function RunName({ run }: { run: ComparedRun }) {
  return <><Link to={comparedHref(run)}>{comparedLabel(run)}</Link><br /><Reported run={run} /></>;
}

const unknown = <span className="data-table__meta">not recorded</span>;

/** The environment each run recorded when it was queued, side by side. */
function WhereTheyRan({ data }: { data: Comparison }) {
  const labels = data.runs.map(comparedLabel);
  return (
    <Section title="Where each run trained" id="compare-where">
      <TableScroll label="Table of where each run trained">
        <table className="data-table">
          <caption className="compare-caption">Where each run trained, as each run recorded it when it was queued</caption>
          <thead>
            <tr>
              <th scope="col">Run</th>
              <th scope="col">Machine</th>
              <th scope="col">Status</th>
              <th scope="col">Device used</th>
              <th scope="col" className="data-table__num">CPU threads</th>
              <th scope="col">Lab version</th>
              <th scope="col">PyTorch</th>
              <th scope="col">Python</th>
              <th scope="col">Operating system</th>
            </tr>
          </thead>
          <tbody>
            {data.runs.map((run) => (
              <tr key={run.key}>
                <th scope="row" className="data-table__mono"><RunName run={run} /></th>
                <td>{run.machine ? <>{run.machine.name}{run.machine.removed ? <><br /><span className="data-table__meta">removed from this lab; the copy stays</span></> : null}</> : "This lab"}</td>
                <td>{run.status ? <RunStatusWord status={run.status} /> : unknown}</td>
                <td className="data-table__mono">{run.device ?? unknown}</td>
                <td className="data-table__num">{run.environment?.threads != null ? formatCount(run.environment.threads) : unknown}</td>
                <td className="data-table__mono">{run.environment?.lab_version ?? unknown}</td>
                <td className="data-table__mono">{run.environment?.torch_version ?? unknown}</td>
                <td className="data-table__mono">{run.environment?.python_version ?? unknown}</td>
                <td>{run.environment ? [run.environment.operating_system, run.environment.machine].filter(Boolean).join(", ") || unknown : unknown}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <p className="section__note">
        A run on another machine is read from the copy this lab keeps of what that machine reported; this page asks no machine anything.
        The device is the one each run used; the others are as recorded when it was queued. Each lab uses half its processor's threads unless
        it was started with another number, and a run on the processor goes as fast as those threads allow.
      </p>
      <Versions data={data} labels={labels} />
    </Section>
  );
}

function Versions({ data, labels }: { data: Comparison; labels: string[] }) {
  const changed = data.runs.filter((run) => run.machine?.lab_version_now && run.environment?.lab_version && run.machine.lab_version_now !== run.environment.lab_version);
  const plain = data.runs.filter((run) => !/\+[0-9a-f]{7,}$/.test(run.environment?.lab_version ?? "")).map(comparedLabel);
  return <>
    {data.versions.state === "differ" && <p className="note" role="note">
      Lab versions differ: the training code may differ, so differences in loss can come from that as well as the hardware.
    </p>}
    {data.versions.state === "same" && <p className="section__note">Every run recorded the same lab version, with the commit its code came from.</p>}
    {data.versions.state === "unknown" && <p className="section__note">
      Whether these labs ran the same code cannot be told: {plain.length ? plain.join(", ") : labels.join(", ")} recorded {plain.length === 1 ? "its" : "their"} lab
      version without the commit it was made from (or no version), and two copies of different code can carry the same package version.
    </p>}
    {changed.map((run) => <p key={run.key} className="section__note">
      {run.machine?.name} now reports lab version {run.machine?.lab_version_now}; {comparedLabel(run)} recorded {run.environment?.lab_version} when it was queued.
    </p>)}
  </>;
}

/** What was checked equal, and why the runs are not like for like if they are not. */
function LikeForLike({ data }: { data: Comparison }) {
  const byKey = new Map(data.runs.map((run) => [run.key, run]));
  const { settings_checked: checked } = data.like_for_like;
  const remote = data.runs.some((run) => run.machine);
  return (
    <Section title="Like for like?" id="compare-like">
      {data.reasons.length === 0
        ? <p><strong>Yes, as far as the runs recorded.</strong> Speed and losses below are compared.</p>
        : <>
          <p><strong>Not yet.</strong> Speed is not compared below until these are resolved:</p>
          <ul className="compare-reasons">
            {data.reasons.map((reason, index) => {
              const run = reason.run ? byKey.get(reason.run) : undefined;
              return <li key={`${reason.code}-${reason.run ?? ""}-${index}`}>
                {reasonWords(reason.code, run ? comparedLabel(run) : "A run", run?.machine?.name ?? null, data.like_for_like.settings_differ)}
              </li>;
            })}
          </ul>
        </>}
      <p className="section__note">
        Checked equal: the {formatCount(checked.length)} settings the runs trained with ({checked.join(", ")}), the seed among them; and the
        SHA-256 hashes of the training text, the validation text and the tokeniser each run recorded. The device asked for is not compared;
        the device each run used is shown below.
        {remote ? " For a run on another machine, the settings are those this lab sent, which a machine accepts only as sent, and the hashes are those in its report." : ""}
      </p>
    </Section>
  );
}

function losses(value: number): string {
  return String(value);
}

/** Whether the losses at the steps both runs recorded are the same, run by run against the first. */
function LossAgreement({ data }: { data: Comparison }) {
  const byKey = new Map(data.runs.map((run) => [run.key, run]));
  if (data.reasons.some((reason) => reason.code === "different_settings" || reason.code === "different_data")) return null;
  return <>
    {data.losses.map((match) => {
      const run = byKey.get(match.run);
      const against = byKey.get(match.against);
      if (!run || !against) return null;
      const one = comparedLabel(run);
      const other = comparedLabel(against);
      if (match.steps_compared === 0) {
        return <p key={match.run} className="section__note">{one} and {other} have no step recorded by both yet, so their losses cannot be compared.</p>;
      }
      if (match.identical) {
        return <p key={match.run}>
          <strong>Identical losses.</strong> At all {formatCount(match.steps_compared)} steps both recorded, {one} and {other} have the same training-batch loss,
          {match.evals_compared ? ` and the same validation loss at all ${formatCount(match.evals_compared)} evaluations,` : ""} to the last digit recorded.
        </p>;
      }
      const first = match.first_difference;
      return <div key={match.run}>
        <p>
          <strong>The losses differ.</strong>{" "}
          {first ? <>The first step both recorded at which they differ is step {formatCount(first.step)}: the {first.what} loss of {one} is{" "}
            <span className="num">{losses(first.values[1])}</span> and of {other} <span className="num">{losses(first.values[0])}</span>, a difference
            of <span className="num">{threeFigures.format(first.difference)}</span>.</> : null}
          {match.largest_difference !== null ? <> The largest difference at any step both recorded is <span className="num">{threeFigures.format(match.largest_difference)}</span>
            {" "}({formatCount(match.differing)} of {formatCount(match.steps_compared + match.evals_compared)} matched values differ).</> : null}
        </p>
        <PossibleCauses runs={[against, run]} />
      </div>;
    })}
  </>;
}

/** The design's possible causes of different losses from the same settings, data and seed, each with both runs' recorded values. Not measured: offered, not asserted. */
function PossibleCauses({ runs }: { runs: [ComparedRun, ComparedRun] }) {
  const pair = (read: (run: ComparedRun) => string | null | undefined) => {
    const values = runs.map((run) => read(run) ?? "not recorded");
    return values[0] === values[1] ? `${values[0]} on both` : `${values[0]} and ${values[1]}`;
  };
  return <>
    <p className="section__note">Possible causes, not measured here; each can change the order of the arithmetic or its rounding, and a small difference grows as training goes on:</p>
    <ul className="section__note">
      <li>the device: {pair((run) => run.device)};</li>
      <li>library versions: PyTorch {pair((run) => run.environment?.torch_version)}; lab {pair((run) => run.environment?.lab_version)};</li>
      <li>the number of CPU threads: {pair((run) => (run.environment?.threads != null ? String(run.environment.threads) : null))};</li>
      <li>the number type the device computes in, which this lab does not record per run.</li>
    </ul>
  </>;
}

function seconds(value: number | null): string | null {
  return value === null ? null : `${threeFigures.format(value)} s`;
}

/** Each run's own speed, time to the target loss and peak memory, each measured by its own machine. */
function SpeedAndMemory({ data, targetText, setTargetText }: { data: Comparison; targetText: string; setTargetText: (text: string) => void }) {
  const inputId = useId();
  const typed = targetText.trim() !== "" && (targetFrom(targetText) === null);
  const target = data.target.value;
  const differentMemory = data.devices.same_kind === false;
  return (
    <Section title="Speed and memory" id="compare-speed">
      <Explained id="runs.compare.target_loss">
        {(control) => <div className="field compare-target">
          <label className="field__label" htmlFor={inputId}>Target validation loss</label>
          <input {...control} id={inputId} className="field__input" type="number" inputMode="decimal" min={0} step="any"
            value={targetText} placeholder={data.target.default !== null ? formatLoss(data.target.default) : undefined}
            aria-invalid={typed || undefined} onChange={(event) => setTargetText(event.target.value)} />
        </div>}
      </Explained>
      {typed && <p className="section__note" role="alert">Type a loss above 0, such as 2.5, or clear the box for the default.</p>}
      {data.reasons.length > 0
        ? <p className="section__note">Not compared until the runs are like for like (see above). Each run's own numbers are on its page.</p>
        : <>
          <TableScroll label="Table of speed and memory">
            <table className="data-table">
              <caption className="compare-caption">
                Speed and memory, each measured by the machine that trained the run, with its own clock
              </caption>
              <thead>
                <tr>
                  <th scope="col">Run</th>
                  <th scope="col" className="data-table__num">Mean speed</th>
                  <th scope="col" className="data-table__num">After warm-up (median)</th>
                  <th scope="col" className="data-table__num">Training-step time to reach {target !== null ? formatLoss(target) : "the target"}</th>
                  <th scope="col" className="data-table__num">Peak memory of the lab</th>
                  <th scope="col" className="data-table__num">Peak GPU memory</th>
                </tr>
              </thead>
              <tbody>
                {data.runs.map((run) => {
                  const m = run.measures;
                  return (
                    <tr key={run.key}>
                      <th scope="row" className="data-table__mono"><RunName run={run} /></th>
                      <td className="data-table__num">{m.mean_tokens_per_s !== null ? `${speeds.format(m.mean_tokens_per_s)} tokens/s` : unknown}</td>
                      <td className="data-table__num">{m.median_tokens_per_s_after_warmup !== null
                        ? <>{speeds.format(m.median_tokens_per_s_after_warmup)} tokens/s<br /><span className="data-table__meta">steps {formatCount(data.warmup_steps + 1)} on ({formatCount(m.steps_after_warmup)})</span></>
                        : <span className="data-table__meta">{run.rows.steps <= data.warmup_steps ? `fewer than ${formatCount(data.warmup_steps + 1)} steps` : "not recorded"}</span>}</td>
                      <td className="data-table__num">{m.step_time_to_target !== null
                        ? <>{seconds(m.step_time_to_target)}<br /><span className="data-table__meta">steps 1 to {formatCount(m.target_reached_at_step ?? 0)}</span></>
                        : <span className="data-table__meta">{m.target_reached_at_step === null ? "not reached" : "a step's time is missing"}</span>}</td>
                      <td className="data-table__num">{run.summary?.peak_rss_bytes != null ? formatBytes(run.summary.peak_rss_bytes) : unknown}</td>
                      <td className="data-table__num">{run.summary?.peak_gpu_bytes != null ? formatBytes(run.summary.peak_gpu_bytes)
                        : run.device === "cpu" ? <span className="data-table__meta">no GPU used</span> : unknown}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </TableScroll>
          {differentMemory && <p className="note" role="note">
            Peak memory: not comparable: different kinds of memory. The runs used {data.devices.values.map((device) => device ?? "an unrecorded device").join(" and ")};
            a graphics processor's memory is its own on NVIDIA and shared with the computer on an Apple GPU, and the lab's memory is the whole lab process on each.
          </p>}
        </>}
      <p className="section__note">
        Mean speed is all the tokens trained on over all the time the steps took (evaluations and saves are not in a step's time).{" "}
        <Link to={WARM_UP}>After warm-up</Link> is the median speed of the steps numbered above {formatCount(data.warmup_steps)}: the first steps also set up
        memory and, on a graphics processor, prepare its programs. {formatCount(data.warmup_steps)} is this lab's choice, not a measured boundary.{" "}
        <Link to={TIME_TO_LOSS}>Training-step time to reach a loss</Link> adds each step's own seconds from step 1 to the first evaluation at or below the
        target{data.target.default !== null ? ` (by default ${formatLoss(data.target.default)}, the higher of the runs' final validation losses, so every run reached it)` : ""};
        evaluation and save time are left out, and it is never a difference between two machines' clocks. Anything else a machine was doing at the time is not
        recorded with the run, and can make two runs on the same hardware differ. The lab's peak memory is the whole lab process, sampled every 2 seconds, so a
        briefer peak can be missed.
      </p>
    </Section>
  );
}

function SettingsThatDiffer({ data, fields }: { data: Comparison; fields: SettingField[] }) {
  const names = data.like_for_like.settings_differ;
  if (names.length === 0) return null;
  return (
    <Section title="Settings that differ" id="compare-settings">
      <TableScroll label="Table of settings that differ">
        <table className="data-table">
          <caption className="compare-caption">Settings that differ</caption>
          <thead><tr><th scope="col">Setting</th>{data.runs.map((run) => <th key={run.key} scope="col" className="data-table__mono">{comparedLabel(run)}</th>)}</tr></thead>
          <tbody>
            {names.map((name) => {
              const field = fields.find((one) => one.name === name);
              return <tr key={name}><th scope="row">{field?.label ?? name}</th>
                {data.runs.map((run) => <td key={run.key} className="data-table__mono">{formatSetting(field, run.settings[name])}</td>)}</tr>;
            })}
          </tbody>
        </table>
      </TableScroll>
    </Section>
  );
}

/**
 * Whether every run drew the same training windows, so one chart is fair (as
 * `compare.ts matchedLossWindows` asks of runs made here): the same recorded text and
 * tokeniser, and the same seed, batch size, context, mask and sampling. Other settings
 * (a learning rate, say) change the losses but not which windows were drawn.
 */
function sameWindows(data: Comparison): boolean {
  if (data.like_for_like.same_data !== true) return false;
  const windows = (run: ComparedRun) => {
    const { seed, batch_size: batch, block_size: block, use_causal_mask: mask, sampling } = run.settings;
    return [seed, batch, block].every((value) => typeof value === "number" && Number.isSafeInteger(value))
      ? JSON.stringify([seed, batch, block, mask !== false, sampling ?? "random"]) : null;
  };
  const known = data.runs.map(windows);
  return known[0] !== null && known.every((value) => value === known[0]);
}

/** The losses of every run: a local run's live from its own `/losses`, a remote one's from its copy. */
function LossesAndSamples({ data }: { data: Comparison }) {
  const local = data.runs.filter((run) => !run.machine).map((run) => run.run_id);
  const queries = useRunLosses(local);
  const failed = queries.find((query) => query.isError && query.data === undefined);
  if (failed) return <ErrorState error={failed.error} retry={() => void failed.refetch()} />;
  if (queries.some((query) => query.data === undefined)) return <Loading label="Loading the losses" />;
  const losses: RunLosses[] = data.runs.map((run) => run.machine
    ? { steps: [], evals: run.evals ?? [], tokens_per_step: run.tokens_per_step }
    : queries[local.indexOf(run.run_id)]?.data as RunLosses);
  const labels = data.runs.map(comparedLabel);
  const comparable = sameWindows(data);
  if (losses.every((one) => one.evals.length === 0)) {
    return <Empty title="No evaluations yet" hint="The losses and samples appear here from each run's first evaluation." />;
  }
  return <>
    <LossChart labels={labels} keys={data.runs.map((run) => run.key)} losses={losses} comparable={comparable}>
      {data.runs.some((run) => run.evals_thinned) && <p className="section__note">A copy with more than 1,000 evaluations is drawn from 1,000 of them, evenly spaced, with its last.</p>}
      <LossAgreement data={data} />
    </LossChart>
    <Section title="Samples" id="compare-samples">
      <SampleSet runs={data.runs.map((run) => ({ key: run.key, label: comparedLabel(run), href: comparedHref(run, "#samples") }))} losses={losses} />
    </Section>
  </>;
}

/** Words for a refusal that names one id of the address. */
function EntryError({ error, entries }: { error: unknown; entries: CompareEntry[] }) {
  const machines = useQuery(machinesQuery);
  const entry = error instanceof ApiError && typeof error.fields.entry === "string" ? entries.find((one) => one.key === error.fields.entry) : undefined;
  if (error instanceof ApiError && error.code === "fleet_remote_run_unknown" && entry?.machine) {
    const name = machines.data?.find((machine) => machine.machine === entry.machine)?.name;
    return <Empty
      title="No copy of that run here"
      hint={`This lab keeps no copy of run ${entry.run} from ${name ? `the machine ${name}` : `machine ${shortId(entry.machine, "machine")}`}: the copy was forgotten here, or the run was never sent from this lab. The run itself, if it still exists, stays on that machine.`}
      action={<Link className="button button--primary" to="/runs">Choose runs</Link>}
    />;
  }
  return <ErrorState error={error} />;
}

/** The comparison of `entries`, at least one of them a run on another machine. */
export function FleetComparisonView({ entries }: { entries: CompareEntry[] }) {
  const [targetText, setTargetText] = useState("");
  // The target is asked for once typing pauses, not at every key: each answer reads every copy again.
  const [target, setTarget] = useState<number | null>(null);
  useEffect(() => {
    const timer = window.setTimeout(() => setTarget(targetFrom(targetText)), TYPING_PAUSE_MS);
    return () => window.clearTimeout(timer);
  }, [targetText]);
  const client = useQueryClient();
  const query = useQuery({ ...comparisonQuery(entries, target), placeholderData: keepPreviousData });
  // A refusal of a later question (a target, say) keeps the comparison already shown.
  const shownBefore = useRef<Comparison | undefined>(undefined);
  if (query.data !== undefined) shownBefore.current = query.data;
  const data = query.data ?? shownBefore.current;
  const kinds = useQuery(kindsQuery);
  const localIds = useMemo(() => entries.filter((entry) => !entry.machine).map((entry) => entry.run), [entries]);
  useLiveEvents((event: LabEvent) => {
    // A local run that ends or evaluates changes its own numbers: read the comparison again.
    if ((event.type === "run.status" || event.type === "run.eval") && localIds.includes(event.run_id)) {
      void client.invalidateQueries({ queryKey: ["fleet", "compare"] });
    }
  });
  if (data === undefined) {
    return query.isError ? <EntryError error={query.error} entries={entries} /> : <Loading label="Reading the runs and the copies kept here" />;
  }
  const fields = kinds.data?.find((kind) => kind.id === "gpt")?.settings.fields ?? [];
  return (
    <div className="compare">
      <p>
        Runs made here beside runs this lab sent to other machines. Everything is read from this lab: its own runs, and the copy it keeps of what each
        machine reported, with the time it was fetched. No machine is asked while this page is open; a remote run's own page fetches newer rows.
      </p>
      <LikeForLike data={data} />
      <WhereTheyRan data={data} />
      <SpeedAndMemory data={data} targetText={targetText} setTargetText={setTargetText} />
      {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
      <LossesAndSamples data={data} />
      <SettingsThatDiffer data={data} fields={fields} />
      <p className="section__note">
        Comparing saved models and training by hand are not offered here: they read each run's saved weights in this lab, and the weights of a run on
        another machine stay on that machine. Where the time goes inside each step is not shown here: this comparison reads only each run's step and evaluation rows.
      </p>
    </div>
  );
}

