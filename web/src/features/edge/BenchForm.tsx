/**
 * Sections 2 and 3 of Speed, size and quality: choose the model, see what the bench will
 * write before anything runs, and start or stop it. The plan is worked out from the shapes
 * by the server (`GET /api/edge/plan`); nothing runs until Start.
 */
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import type { RunInfo } from "../../api/types";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { formatBytes, formatCount } from "../../components/format";
import { runOptionLabel, useRecordNames, type RecordNames } from "../../components/recordNames";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { planQuery, useBenchJob, type Device, type EdgeOverview, type EdgeRunRow } from "./edgeApi";

const STAGES: Record<string, string> = {
  opening: "Opening the saved steps", "reading held-back text": "Reading the held-back text",
  "making variants": "Making the variants", "measuring quality": "Measuring quality, one new process a variant",
  timing: "Timing the cold-start ladder, one new process a repetition", saving: "Saving the bench",
};

/** The run as its picker names it, with its shape. */
export function runChoiceLabel(row: EdgeRunRow, names: RecordNames): string {
  const shape = row.n_layer && row.n_embd ? `${row.n_layer} ${row.n_layer === 1 ? "layer" : "layers"} × ${row.n_embd} wide, context ${row.block_size ?? "?"}` : "shape not recorded";
  const run = { id: row.run_id, config: { dataset_id: row.dataset_id, tokeniser_id: row.tokeniser_id } } as unknown as Pick<RunInfo, "id" | "config">;
  return runOptionLabel(run, names, [shape]);
}

/** Why a run cannot be compared with the followed one, or null when it can. */
export function cannotCompare(row: EdgeRunRow, followed: EdgeRunRow): string | null {
  if (row.run_id === followed.run_id) return "the run you chose above";
  if (row.dataset_id !== followed.dataset_id) return "another dataset";
  if (row.tokeniser_id !== followed.tokeniser_id) return "another tokeniser";
  return null;
}

function Plan({ runIds, variants }: { runIds: string[]; variants: EdgeOverview["variants"] }) {
  const plan = useQuery(planQuery(runIds));
  if (plan.isPending) return <Loading label="Working out the files the bench will write" />;
  if (plan.isError) return <ErrorState error={plan.error} retry={() => void plan.refetch()} />;
  const about = (id: string) => variants.find(variant => variant.id === id);
  const label = (id: string) => about(id)?.label ?? id;
  const { data } = plan;
  // With one run the column would say "Chosen run" on every row, and at twice the text size it breaks mid-word.
  const many = data.runs.length > 1;
  return <div className="edge-part">
    <TableScroll label="What the bench will write, worked out before it runs">
      <table className="data-table teaching-table">
        <caption>What the bench will write, worked out from the shapes before it runs</caption>
        <thead><tr>{many && <th scope="col">Run</th>}<th scope="col">Variant</th><th scope="col">Stores</th><th scope="col">Computes in</th><th scope="col">Numbers, worked out</th><th scope="col">File, at most</th></tr></thead>
        <tbody>{data.runs.flatMap((run, index) => run.files.map(file => <tr key={`${run.run_id}-${file.id}`}>
          {many && <td>{index === 0 ? "Chosen run" : `Run ${index + 1}`}</td>}
          <th scope="row">{label(file.id)}</th>
          <td>{about(file.id)?.stores ?? "—"}</td><td>{about(file.id)?.computes_in ?? "—"}</td>
          {file.available
            ? <><td className="edge-figure">{file.worked_out_bytes === null ? "Measured only (PyTorch’s own format)" : `${formatCount(file.worked_out_bytes)} bytes`}</td><td className="edge-figure">{formatBytes(file.at_most_bytes)}</td></>
            : <td colSpan={2}>Not made here: {file.reason}</td>}
        </tr>))}</tbody>
      </table>
    </TableScroll>
    <p>At most <strong>{formatBytes(data.at_most_bytes)}</strong> in all. The lab keeps {formatCount(data.kept.benches)} {data.kept.benches === 1 ? "bench" : "benches"} ({formatBytes(data.kept.bytes)}{data.kept.unfinished ? `, ${formatCount(data.kept.unfinished)} unfinished` : ""}) of at most {formatCount(data.kept.max_benches)} and {formatBytes(data.kept.max_bytes)}, and this disk has {formatBytes(data.free_disk_bytes)} free. A <GlossaryTerm term="Safetensors">safetensors</GlossaryTerm> file adds its header; “at most” allows 64 <GlossaryTerm term="Kibibyte">KiB</GlossaryTerm> a file for it.</p>
    {!data.fits && <p role="alert">This bench would not fit: {data.reason}</p>}
  </div>;
}

/** Choose the runs and settings, see the plan, and start or stop the bench. */
export function BenchForm({ overview, initialRun, onMade }: { overview: EdgeOverview; initialRun?: string | null; onMade: (benchId: string) => void }) {
  const names = useRecordNames();
  const runs = overview.runs;
  const [runId, setRunId] = useState(initialRun ?? "");
  const [step, setStep] = useState("");
  const [second, setSecond] = useState("");
  const [third, setThird] = useState("");
  const [device, setDevice] = useState<Device>(overview.default_device);
  const [threads, setThreads] = useState(String(overview.default_threads));
  const [prompt, setPrompt] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const job = useBenchJob(onMade);
  const stop = useExplained("edge.bench.stop", "action");
  // Start disables its button and Stop removes its own, so focus moves to the line that
  // says what happened, once when the bench starts and once when it ends.
  const statusLine = useRef<HTMLDivElement>(null);
  const failed = !job.busy && job.error != null;
  const happened = job.busy ? "running" : failed ? "failed" : job.status?.state ?? "idle";
  useEffect(() => { if (happened !== "idle") statusLine.current?.focus(); }, [happened]);
  if (!runs.length) return <Empty title="No saved GPT yet"
    hint="The bench measures a GPT you trained. Train one on Train; when it has saved a step, come back."
    action={<Link className="button" to="/train/lesson">Train a GPT</Link>} />;
  const followed = runs.find(row => row.run_id === runId) ?? runs[0]!;
  // A link from Chat or the Model tree names its run; one that is not listed here (deleted,
  // archived, or with no saved step) is said, not silently swapped for the first run.
  const unlisted = initialRun && runId === initialRun && !runs.some(row => row.run_id === initialRun) ? initialRun : null;
  const chosenStep = step === "" ? followed.last_step : Number(step);
  const others = [second, third].filter(id => id && runs.some(row => row.run_id === id && !cannotCompare(row, followed)));
  const runIds = [followed.run_id, ...new Set(others)];
  const chosen = runIds.map(id => runs.find(row => row.run_id === id)!);
  const isPrivate = chosen.some(row => row.private);
  const sizeUnknown = chosen.some(row => row.vocab_size === null);
  const busy = job.busy || overview.busy.bench;
  const blocked = busy || !!overview.busy.excluded || (isPrivate && !confirmed) || prompt.length > overview.limits.max_prompt_characters;
  function start() {
    if (blocked) return;
    void job.start({ run_ids: runIds, step: chosenStep, device, threads: Number(threads), prompt: prompt.trim() ? prompt : null,
      confirm_private: isPrivate && confirmed });
  }
  const compareOptions = (current: string) => runs.map(row => {
    const reason = cannotCompare(row, followed);
    return <option key={row.run_id} value={row.run_id} disabled={!!reason && row.run_id !== current}>{runChoiceLabel(row, names)}{reason ? ` (not comparable: ${reason})` : ""}</option>;
  });
  const s = job.status;
  return <form className="edge-form" onSubmit={event => { event.preventDefault(); start(); }}>
    <fieldset disabled={busy} className="edge-fields">
      <legend>Choose your model</legend>
      {unlisted && <p className="edge-caption edge-wide" role="status">The link named run {unlisted}, which is not a saved lab GPT in this lab (it may have been deleted or archived, or have no saved step), so the first run in the list is chosen instead.</p>}
      <Explained id="edge.bench.run">{control => <label>Run to bench<select {...control} value={followed.run_id} onChange={event => { setRunId(event.target.value); setStep(""); setConfirmed(false); }}>
        {runs.map(row => <option key={row.run_id} value={row.run_id}>{runChoiceLabel(row, names)}</option>)}
      </select></label>}</Explained>
      <Explained id="edge.bench.step">{control => <label>Saved step<select {...control} value={String(chosenStep)} onChange={event => setStep(event.target.value)}>
        {[...followed.steps].reverse().map(saved => <option key={saved} value={saved}>Step {formatCount(saved)}{saved === followed.last_step ? " (the last save)" : ""}</option>)}
      </select></label>}</Explained>
      <Explained id="edge.bench.compare_second">{control => <label>Second run to compare sizes<select {...control} value={second} onChange={event => { setSecond(event.target.value); setConfirmed(false); }}>
        <option value="">None</option>{compareOptions(second)}
      </select></label>}</Explained>
      <Explained id="edge.bench.compare_third">{control => <label>Third run to compare sizes<select {...control} value={third} onChange={event => { setThird(event.target.value); setConfirmed(false); }}>
        <option value="">None</option>{compareOptions(third)}
      </select></label>}</Explained>
    </fieldset>
    <fieldset disabled={busy} className="edge-fields">
      <legend>Before you start</legend>
      {overview.devices.length > 1
        ? <Explained id="edge.bench.device">{control => <label>Device to time on<select {...control} value={device} onChange={event => setDevice(event.target.value as Device)}>
          {overview.devices.map(name => <option key={name} value={name}>{name === "cpu" ? "CPU" : "MPS (the Mac’s graphics processor)"}</option>)}
        </select></label>}</Explained>
        : <p className="edge-caption">The ladder is timed on the <GlossaryTerm term="CPU">CPU</GlossaryTerm>. MPS, the Mac’s graphics processor, is not available on this computer, so it is not offered.</p>}
      <Explained id="edge.bench.threads">{control => <label>Threads<select {...control} value={threads} onChange={event => setThreads(event.target.value)}>
        {overview.threads.map(count => <option key={count} value={count}>{count}</option>)}
      </select></label>}</Explained>
      <Explained id="edge.bench.prompt">{control => <label className="edge-wide">Prompt<textarea {...control} rows={2} maxLength={overview.limits.max_prompt_characters} value={prompt} onChange={event => setPrompt(event.target.value)} /></label>}</Explained>
      {isPrivate && <Explained id="edge.bench.confirm_private">{control => <label className="edge-check edge-wide"><input {...control} type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} />Use this private data for the bench</label>}</Explained>}
    </fieldset>
    <p>Each variant gets {overview.limits.repetitions} new processes with {overview.limits.warm_replies} warm replies of {overview.limits.max_new_tokens} tokens in each, <GlossaryTerm term="Greedy">greedy</GlossaryTerm>, and one more process for its quality. A process that is not ready within {overview.limits.startup_seconds} seconds is stopped and the bench says so. The chosen run’s save is {chosen[0]!.f32_bytes === null ? "of a size the lab can work out only from the save itself, since its tokeniser is gone" : <>about {formatBytes(chosen[0]!.f32_bytes)} of 32-bit weights</>}. If that save is a <GlossaryTerm term="Full checkpoint">full checkpoint</GlossaryTerm>, it also holds the optimiser’s two averages, so it is about three times the weights; the bench writes the weights only.</p>
    {sizeUnknown
      ? <p className="edge-caption">A run’s tokeniser is no longer in the lab, so its files cannot be worked out before the bench opens its save. The bench still measures their real sizes.</p>
      : <Plan runIds={runIds} variants={overview.variants} />}
    {overview.busy.excluded && <p role="alert">{overview.busy.excluded}, so a bench cannot start now. Wait for it to finish.</p>}
    {overview.busy.bench && !job.busy && <p role="alert">A bench is already running in this lab. Wait for it to finish; it appears under Saved benches.</p>}
    <div className="edge-actions">
      <Explained action="edge.bench.start">{control => <button {...control} className="button button--primary" disabled={blocked}>Start the bench</button>}</Explained>
      {job.busy && <><button type="button" className="button" data-action="edge.bench.stop" aria-describedby={stop.help.describedId} onClick={job.cancel}>Stop the bench</button><ControlHelp {...stop.help} /></>}
    </div>
    <div role="status" aria-live="polite" className="edge-status" tabIndex={-1} ref={statusLine}>
      {job.busy && !s && "Waiting for the lab…"}
      {s?.state === "running" && <>{STAGES[s.stage] ?? s.stage} · {s.elapsed_seconds.toFixed(0)} s{s.total > 0 && <> · {formatCount(s.done)} of {formatCount(s.total)} <progress value={s.done} max={s.total} aria-label={STAGES[s.stage] ?? s.stage} /></>}</>}
      {s?.state === "completed" && `Measured in ${s.elapsed_seconds.toFixed(0)} s on this computer. The bench is open below.`}
      {s?.state === "cancelled" && "Stopped. Nothing was kept."}
      {failed && (s?.state === "failed" ? "The bench did not finish. Nothing was kept; the reason is below." : "The bench could not start; the reason is below.")}
    </div>
    {job.error != null && <ErrorState error={job.error} />}
  </form>;
}
