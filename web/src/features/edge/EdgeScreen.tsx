/**
 * Speed, size and quality (`/edge`, lab-4gh.9): where a model runs, how long the person
 * waits, what the first request after a quiet spell costs, and what shrinking it changes,
 * measured on a GPT the person trained. Sections 1 to 10 of the design
 * (`docs/superpowers/specs/2026-12-26-edge-inference-lesson-design.md`).
 *
 * Opening the screen reads the overview and the saved benches only; nothing starts and
 * nothing is contacted until a button is pressed. Every figure about the person's model is
 * from their own saved bench.
 */
import { useLayoutEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { formatBytes, formatCount } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { BenchForm } from "./BenchForm";
import { ColdStartLadder } from "./ColdStartLadder";
import { benchesQuery, benchQuery, overviewQuery, type BenchSummary, type EdgeOverview } from "./edgeApi";
import { NearOrFar } from "./NearOrFar";
import { OllamaReference } from "./OllamaReference";
import { ReadIt } from "./ReadIt";
import { SizeAgainstQuality } from "./SizeAgainstQuality";
import { VariantQuality } from "./VariantQuality";
import { VariantSpeed } from "./VariantSpeed";
import { WherePanel } from "./WherePanel";
import "./edge.css";

const when = (iso: string) => iso.replace("T", " ").slice(0, 16);

function benchLabel(summary: BenchSummary): string {
  const runs = summary.runs.map(run => `run ${run.run_id} step ${formatCount(run.step)}`).join(", ");
  return `${when(summary.made_at)} · ${runs} · ${summary.device.toUpperCase()}${summary.runs.some(run => run.private) ? " · private" : ""}`;
}

/** One saved bench, opened (a private one only after the person confirms), sections 4 to 8 and 10. */
function SavedBench({ summary, overview }: { summary: BenchSummary; overview: EdgeOverview | undefined }) {
  const isPrivate = summary.runs.some(run => run.private);
  const [confirmed, setConfirmed] = useState(false);
  const bench = useQuery({ ...benchQuery(summary.id, confirmed), enabled: !isPrivate || confirmed });
  if (isPrivate && !confirmed) return <section className="edge-section" aria-label="A private bench">
    <p>This bench was made from a run trained on private data. Its replies come from that data.</p>
    <Explained id="edge.benches.confirm_private">{control => <label className="edge-check"><input {...control} type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} />Open this private bench</label>}</Explained>
  </section>;
  if (bench.isError) return <ErrorState error={bench.error} retry={() => void bench.refetch()} />;
  if (bench.isPending) return <Loading label="Opening the bench" />;
  const data = bench.data;
  const known = new Set(overview?.runs.map(run => run.run_id) ?? []);
  return <div className="edge-bench">
    <section className="edge-section" aria-labelledby="edge-this-bench-heading">
      <h2 id="edge-this-bench-heading">This bench</h2>
      <dl className="edge-facts">
        <div><dt>Made</dt><dd>{when(data.made_at)} UTC</dd></div>
        <div><dt>Device, threads</dt><dd>{data.settings.device.toUpperCase()}, {data.settings.threads}</dd></div>
        <div><dt>New processes a variant</dt><dd>{data.settings.repetitions}, with {data.settings.warm_replies} warm replies each</dd></div>
        <div><dt>Prompt</dt><dd>{formatCount(data.settings.prompt_ids.length)} tokens, {data.settings.prompt_source === "typed" ? "typed" : "from the held-back text"}</dd></div>
        <div><dt>Computer</dt><dd>{data.conditions.platform}, {data.conditions.machine}, Python {data.conditions.python}, PyTorch {data.conditions.torch}</dd></div>
      </dl>
      <ul aria-label="The runs this bench measured">{data.runs.map((run, index) => <li key={run.run_id}>
        {index === 0 ? "Chosen run" : `Run ${index + 1}`}: <Link to={`/runs/${run.run_id}`}>run {run.run_id}</Link>, step {formatCount(run.step)}, {formatCount(run.parameters)} <GlossaryTerm term="Parameter">parameters</GlossaryTerm>; its {run.original_kind} is {formatBytes(run.original_file_bytes)}{overview && !known.has(run.run_id) ? ". This run is no longer in the lab; the bench still opens" : ""}.
      </li>)}</ul>
    </section>
    <ColdStartLadder bench={data} />
    <VariantSpeed bench={data} />
    <VariantQuality bench={data} />
    <SizeAgainstQuality bench={data} />
    <NearOrFar bench={data} confirmedPrivate={isPrivate && confirmed} />
    <ReadIt bench={data} />
  </div>;
}

export function EdgeScreen() {
  const [search, setSearch] = useSearchParams();
  const client = useQueryClient();
  const overview = useQuery(overviewQuery);
  const benches = useQuery(benchesQuery);
  const chosen = benches.data?.find(summary => summary.id === search.get("bench")) ?? benches.data?.[0];
  const [deleted, setDeleted] = useState<string | null>(null);
  const deletedLine = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => { if (deleted) deletedLine.current?.focus(); }, [deleted]);
  function open(id: string) {
    setSearch(previous => { const params = new URLSearchParams(previous); params.set("bench", id); return params; }, { replace: true });
  }
  function made(id: string) {
    setDeleted(null);
    void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
    void client.invalidateQueries({ queryKey: ["storage"] });
    void client.invalidateQueries({ queryKey: benchesQuery.queryKey }).then(() => open(id));
  }
  return <Page title="Speed, size and quality"
    lede="Where a model runs, how long the person waits, what the first request after a quiet spell costs, and what shrinking it changes, measured on a GPT you trained, on this computer.">
    <div className="edge">
      <WherePanel />
      <section className="edge-section" aria-labelledby="edge-start-heading">
        <h2 id="edge-start-heading">Choose your model and start the bench</h2>
        <p>The bench makes six variants of one saved step, writes each as a file, then measures each in new processes: its quality against the 32-bit model, and its cold start and speed. Nothing already saved is changed. Opening this screen starts nothing.</p>
        {overview.isError ? <ErrorState error={overview.error} retry={() => void overview.refetch()} />
          : overview.isPending ? <Loading label="Reading your saved GPT runs" />
          : <BenchForm overview={overview.data} initialRun={search.get("run")} onMade={made} />}
      </section>
      <section className="edge-section" aria-labelledby="edge-saved-heading">
        <h2 id="edge-saved-heading">Saved benches</h2>
        {deleted ? <p className="note" role="status" tabIndex={-1} ref={deletedLine}>{deleted}</p> : null}
        {benches.isError ? <ErrorState error={benches.error} retry={() => void benches.refetch()} />
          : benches.isPending ? <Loading label="Reading the saved benches" />
          : !benches.data.length || !chosen
            ? <Empty title="No bench saved yet" hint="Start one above: every figure below it is measured on this computer from a GPT you trained." />
            : <Explained id="edge.benches.bench">{control => <label className="edge-picker">Saved bench<select {...control} value={chosen.id} onChange={event => open(event.target.value)}>
              {benches.data.map(summary => <option key={summary.id} value={summary.id}>{benchLabel(summary)}</option>)}
            </select></label>}</Explained>}
        {chosen && <ConfirmDeletion key={chosen.id} label="Delete this bench" title="Delete this bench?"
          load={serverDeletion("edge-bench", chosen.id).load} confirm={serverDeletion("edge-bench", chosen.id).confirm}
          keeps={<p>The runs it measured are kept, with their own saves.</p>}
          onDeleted={preview => {
            const gone = chosen.id;
            setDeleted(`Deleted the bench${preview.bytes == null ? "" : ` (${formatBytes(preview.bytes)})`}.`);
            setSearch(previous => { const params = new URLSearchParams(previous); params.delete("bench"); return params; }, { replace: true });
            client.setQueryData<BenchSummary[]>(benchesQuery.queryKey, list => list?.filter(summary => summary.id !== gone));
            void client.invalidateQueries({ queryKey: benchesQuery.queryKey });
            void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
            void client.invalidateQueries({ queryKey: ["storage"] });
          }} />}
      </section>
      {chosen && <SavedBench key={chosen.id} summary={chosen} overview={overview.data} />}
      <OllamaReference />
    </div>
  </Page>;
}
