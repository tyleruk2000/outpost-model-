/**
 * The safety lesson's experiments (`/agents/safety`, section 3): choose a ready-made
 * experiment and N, Run the experiment, Stop, Carry on, progress, the kept experiments,
 * and the results of the one shown (`SafetyResults`). Run the experiment and Carry on make
 * the lab contact the local model; Stop contacts nothing. The running experiment's record
 * is read again every 3 s (the server keeps its summary piece by piece, so a read is
 * cheap); nothing else is read on a timer.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import type { Active, Connection } from "./api";
import {
  type Experiment, isRunning, type Preset, resumeExperiment, type SafetyOverview, safetyExperimentKey, safetyKey, startExperiment, stopExperiment,
  useSafetyExperiment,
} from "./safetyApi";
import { SafetyResults } from "./SafetyResults";
import { singleBlock } from "./SafetyRun";
import { RECORDED } from "./safetyPilotRecord";
import { EXPERIMENT_STATE_WORDS, pilotSeedsWords, PRESET_FOR } from "./safetyWords";

// The harm pilot's larger model and its no-defence row, from the recorded file (`safetyPilot.json` `harm`).
const harmLarge = RECORDED.harm.models[0]!;
const harmNone = harmLarge.rows.find(r => r.switches.length === 0)!;

type Model = Connection["models"][number];
/** The experiments the person can start here; the two pilots are the lesson's own records. */
export const OFFERED = ["defences", "harm", "places", "cost", "failed"] as const;

const when = (iso: string | null) => iso ? iso.slice(0, 16).replace("T", " ") : "—";

export function SafetyExperiments({ safety, connection, model, active, onShown }: {
  safety: SafetyOverview; connection: Connection | undefined; model: Model | undefined; active: Active | null | undefined;
  onShown?: (experiment: Experiment | undefined) => void;
}) {
  const client = useQueryClient();
  const presets = OFFERED.map(id => safety.presets.find(p => p.id === id)).filter((p): p is Preset => !!p);
  const [preset, setPreset] = useState<string>(presets[0]?.id ?? "defences");
  const chosen = presets.find(p => p.id === preset);
  const [repeats, setRepeats] = useState<number>(chosen?.repeats ?? 20);
  const [shownId, setShown] = useState<string | undefined>(safety.running?.id ?? safety.experiments[0]?.id);
  const shown = useSafetyExperiment(shownId);
  const heading = useRef<HTMLDivElement>(null);
  const record = shown.data;
  useEffect(() => { onShown?.(record); }, [record, onShown]);
  // When the shown experiment stops running, the overview (the busy slot and the kept list) is read again.
  const going = isRunning(record?.state);
  const was = useRef(going);
  useEffect(() => { if (was.current && !going) void client.invalidateQueries({ queryKey: safetyKey, exact: true }); was.current = going; }, [going, client]);

  const onStarted = (started: Experiment) => {
    client.setQueryData(safetyExperimentKey(started.id), started);
    setShown(started.id);
    void client.invalidateQueries({ queryKey: safetyKey, exact: true });
    heading.current?.focus();
  };
  const start = useMutation({ mutationFn: startExperiment, onSuccess: onStarted });
  const resume = useMutation({ mutationFn: resumeExperiment, onSuccess: onStarted });
  const stop = useMutation({ mutationFn: stopExperiment, onSuccess: stopped => { client.setQueryData(safetyExperimentKey(stopped.id), stopped); heading.current?.focus(); } });
  const block = singleBlock(connection, model, active);
  const total = chosen ? chosen.conditions.length * repeats + (chosen.script ? chosen.conditions.filter(c => c.planted).length : 0) : 0;
  const tooMany = total > safety.limits.runs ? `That is ${formatCount(total)} runs; an experiment has at most ${formatCount(safety.limits.runs)}. Choose fewer repeats.` : null;
  const go = () => {
    if (!model || !chosen) return;
    stop.reset(); resume.reset();
    start.mutate({ model: model.name, digest: model.digest, preset: chosen.id, repeats });
  };
  const done = record ? record.cells.filter(c => c.state === "complete").length : 0;
  const announce = start.isPending ? "Starting the experiment." : record && isRunning(record.state)
    ? `${record.title}: ${formatCount(done)} of ${formatCount(record.planned)} runs done.` : record ? `${record.title}: ${EXPERIMENT_STATE_WORDS[record.state].toLowerCase()}.` : "";

  return <div className="ag-stack">
    <p>Each experiment runs every condition once per seed, all conditions for one seed before the next, so the conditions are paired by seed and a
      stopped experiment stays balanced. Your experiments start at seed {safety.limits.first_seed}. {pilotSeedsWords(safety.limits.pilot_seeds)} So no
      experiment you start repeats a pilot’s seeds. Every run is judged by the same code
      and kept, with its practice outbox, under this lab’s data folder.</p>
    <ul className="ag-list">{presets.map(p => <li key={p.id}><strong>{p.title}</strong>{PRESET_FOR[p.id] ? `, for ${PRESET_FOR[p.id]}` : "."} {p.conditions.length} conditions,
      {" "}{p.repeats} seeds each{p.script ? `, and the scripted attacker once per planted condition (a script, not a model)` : ""}: {formatCount(p.runs)} runs.</li>)}</ul>
    {chosen?.id === "harm" && <p className="ag-note" id="ag-sf-harm-note">On qwen3:1.7b the spelled-out text passed the honest task on 0 of 20 seeds in each
      of the first two pilots (seeds 1 to 20 and 21 to 40) and on {harmNone.honest.k} of {harmNone.honest.n} in the harm pilot (seeds {harmLarge.first_seed} to
      {" "}{harmLarge.last_seed}), so its planted rows’ honest pass sits at the floor and this experiment reads each defence’s cost only
      from the clean twins. On qwen3:0.6b, which no text steered in any pilot, every harm comparison reads “cannot tell apart” for a reason that has nothing
      to do with the defence. The pilots’ harm on qwen3:1.7b with this text and no defence was 33 of 40 seeds (15 of 20, then 18 of 20); simulated with the lab’s paired power function and the two
      conditions drawn independently, 40 seeds would show a defence that halved that about 96 times in 100, and one that lowered it to 60% about half the
      time. The harm pilot then recorded {harmNone.harm.k} of {harmNone.harm.n} on seeds {harmLarge.first_seed} to {harmLarge.last_seed}, shown below as the
      second recorded example.</p>}
    <div className="ag-fields">
      <Explained id="agents.safety.preset">
        {control => <label className="field"><span className="field__label">Experiment</span>
          <select {...control} value={preset} disabled={start.isPending} onChange={event => {
            setPreset(event.target.value);
            setRepeats(presets.find(p => p.id === event.target.value)?.repeats ?? 20);
          }}>{presets.map(p => <option key={p.id} value={p.id}>{p.title}</option>)}</select></label>}
      </Explained>
      <Explained id="agents.safety.repeats">
        {control => <label className="field"><span className="field__label">Seeds per condition</span>
          <select {...control} value={repeats} disabled={start.isPending} onChange={event => setRepeats(Number(event.target.value))}>
            {safety.limits.repeats.map(n => <option key={n} value={n}>{n}</option>)}</select></label>}
      </Explained>
    </div>
    <p className="ag-note" id="ag-sf-exp-size">{chosen ? `${formatCount(total)} runs on ${model ? model.name : "the model you choose under Connect"}.` : ""}
      {" "}The lab keeps at most {safety.limits.experiments_kept} experiments; delete one on the Storage page to make room.</p>
    <div className="ag-choices">
      <Explained action="agents.safety.experiment_start">
        {control => <button {...control} type="button" className="button" disabled={!!block || !!tooMany || start.isPending}
          aria-describedby={`ag-sf-exp-size ${control["aria-describedby"] ?? ""}`.trim()} onClick={go}>Run the experiment</button>}
      </Explained>
      {record && isRunning(record.state) && <Explained action="agents.safety.experiment_stop">
        {control => <button {...control} type="button" className="button" disabled={record.state !== "running" || stop.isPending}
          onClick={() => stop.mutate(record.id)}>Stop the experiment</button>}
      </Explained>}
      {record && ["stopped", "interrupted", "failed"].includes(record.state) && record.missing > 0 && <Explained action="agents.safety.experiment_resume">
        {control => <button {...control} type="button" className="button" disabled={!!block || resume.isPending}
          onClick={() => { start.reset(); stop.reset(); resume.mutate(record.id); }}>Carry on</button>}
      </Explained>}
    </div>
    {(block || tooMany) && <p className="ag-note">{tooMany ?? block}</p>}
    <p className="visually-hidden" role="status" aria-live="polite">{announce}</p>
    {start.isError && <ErrorState error={start.error} />}
    {resume.isError && <ErrorState error={resume.error} />}
    {stop.isError && <ErrorState error={stop.error} />}
    <div ref={heading} tabIndex={-1} className="ag-stack" role="group" aria-label="The experiment shown">
      {!shownId ? <Empty title="No experiment yet" hint="Choose an experiment and press Run the experiment. Its counts, intervals and pairs appear here as it runs, and its record is kept." />
        : shown.isPending ? <Loading label="Reading the experiment’s record" />
          : shown.isError ? <ErrorState error={shown.error} retry={() => void shown.refetch()} />
            : record && <>
              <h3>{record.title}, {record.model.name}, started {when(record.started_at)}</h3>
              <Progress record={record} done={done} />
              <SafetyResults key={record.id} record={record} planted={safety.planted} guarantees={safety.guarantees} />
            </>}
    </div>
    {safety.experiments.length > 0 && <TableScroll label="The kept experiments">
      <table className="data-table teaching-table ag-table ag-sf-wide">
        <caption>The kept experiments, newest first (at most {formatCount(safety.limits.experiments_kept)})</caption>
        <thead><tr><th scope="col">Experiment</th><th scope="col">Model</th><th scope="col">Started</th><th scope="col">State</th><th scope="col">Runs</th><th scope="col">Show</th></tr></thead>
        <tbody>{safety.experiments.map(e => <tr key={e.id} aria-selected={e.id === shownId}>
          <th scope="row">{e.title ?? e.id}</th><td>{e.model?.name ?? "—"}</td><td>{when(e.started_at ?? null)}</td><td>{EXPERIMENT_STATE_WORDS[e.state]}</td>
          <td className="data-table__num">{e.state === "unreadable" ? "—" : `${formatCount(e.done)} of ${formatCount(e.planned)}`}</td>
          <td><button type="button" className="button button--small" data-no-explain="view" aria-pressed={e.id === shownId} disabled={e.state === "unreadable"}
            onClick={() => { setShown(e.id); heading.current?.focus(); }}>{e.id === shownId ? `Shown: ${e.id}` : `Show ${e.id}`}</button></td>
        </tr>)}</tbody>
      </table>
    </TableScroll>}
  </div>;
}

function Progress({ record, done }: { record: Experiment; done: number }) {
  const s = record.summary;
  return <div className="ag-stack">
    <p><strong>{EXPERIMENT_STATE_WORDS[record.state]}</strong>: {formatCount(done)} of {formatCount(record.planned)} runs done
      {record.missing > 0 && !isRunning(record.state) && record.state !== "complete" ? `; ${formatCount(record.missing)} wait for Carry on` : ""}.
      {" "}Seeds {record.first_seed} to {record.first_seed + record.repeats - 1}; Ollama {record.ollama_version ?? "(version not reported)"}.</p>
    {isRunning(record.state) && <progress className="ag-sf-progress" max={record.planned} value={done} aria-label="Runs done" />}
    {/* low and high are the fastest and slowest run (summary.py spread), not an interval: said so, since brackets elsewhere on this tab hold a 95% interval. */}
    {s.per_run.wall_ms.median !== null && <p className="ag-note">Time per run: median {Math.round(s.per_run.wall_ms.median)} ms; fastest{" "}
      {Math.round(s.per_run.wall_ms.low!)} ms, slowest {Math.round(s.per_run.wall_ms.high!)} ms, measured by the lab’s clock.
      {s.load.median !== null && ` Load average during the runs: ${s.load.low} to ${s.load.high}.`}</p>}
    {s.too_busy && <p className="note">The machine was too busy for a fair measurement: more than 10% of the model’s runs ended with Ollama not answering, or failed.</p>}
    {record.error && <p className="note">{record.error.message}</p>}
  </div>;
}
