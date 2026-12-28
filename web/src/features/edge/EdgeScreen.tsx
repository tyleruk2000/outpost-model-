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
import { benchesQuery, benchQuery, overviewQuery, type Bench, type BenchSummary, type EdgeOverview, type VocabToken } from "./edgeApi";
import { NearOrFar } from "./NearOrFar";
import { OllamaReference, ReferenceFigures } from "./OllamaReference";
import { inWords, loadRange, longDate, recorded, recordedKey, recordedLabel, recordedSizes, type RecordedBenchEntry, type RecordedRun } from "./recordedEvidence";
import { ReadIt } from "./ReadIt";
import { runName, SizeAgainstQuality } from "./SizeAgainstQuality";
import { VariantQuality } from "./VariantQuality";
import { VariantSpeed } from "./VariantSpeed";
import { WherePanel } from "./WherePanel";
import { WorkedExample } from "./WorkedExample";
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
  return <BenchView data={bench.data} overview={overview} confirmedPrivate={isPrivate && confirmed} />;
}

const sizeName = (run: RecordedRun) => `${run.preset[0]!.toUpperCase()}${run.preset.slice(1)}`;

/** "a Small, a Tiny and a Medium GPT, each trained for 500 updates", or each run on its own when they differ. */
function madeFrom(runs: (RecordedRun | undefined)[]): string {
  const steps = new Set(runs.map(run => run && Number(run.config.steps)));
  if (runs.length > 1 && runs.every(run => run) && steps.size === 1) {
    return `${inWords(runs.map(run => `a ${sizeName(run!)}`))} GPT, each trained for ${formatCount(Number(runs[0]!.config.steps))} updates`;
  }
  return inWords(runs.map(run => run ? `a ${sizeName(run)} GPT trained for ${formatCount(Number(run.config.steps))} updates` : "a GPT"));
}

interface SamplingPlan { train_tokens: number; epochs: number }

/**
 * For a recorded bench of several runs: what they learned from, how often each went over it
 * and each run's training against held-back loss, from the record, so a loss that rose with
 * size is read as these runs on this sample (review of the second record, 28 December 2026).
 */
function WhatTheRunsWere({ runs }: { runs: (RecordedRun | undefined)[] }) {
  const known = runs.filter((run): run is RecordedRun => run !== undefined);
  const facts = known.map(run => {
    const trainedOn = run.config.trained_on as { sampling_plan?: SamplingPlan } | undefined;
    const splits = (run.config.input_evidence as { splits?: { val?: { tokens?: number } } } | undefined)?.splits;
    return { run, plan: trainedOn?.sampling_plan, held: splits?.val?.tokens, last: run.last_evaluation };
  });
  if (runs.length < 2 || known.length !== runs.length || facts.some(fact => !fact.plan || fact.held === undefined || !fact.last
    || fact.last.train_loss === null) || new Set(facts.map(fact => fact.plan!.train_tokens)).size !== 1
    || new Set(facts.map(fact => fact.held)).size !== 1 || new Set(known.map(run => Number(run.config.steps))).size !== 1) return null;
  const bySize = [...facts].sort((a, b) => a.plan!.epochs - b.plan!.epochs);
  return <p>What these runs were: each learned from the same {formatCount(facts[0]!.plan!.train_tokens)} training tokens of the built-in sample (one token a character), with {formatCount(facts[0]!.held!)} held back. A larger size reads longer windows, so in {formatCount(Number(known[0]!.config.steps))} updates {inWords(bySize.map(({ run, plan }, index) => index === 0
    ? `the ${sizeName(run)} GPT went over the training text about ${formatCount(Math.round(plan!.epochs))} times`
    : `the ${sizeName(run)} GPT about ${formatCount(Math.round(plan!.epochs))}`))}. At its last evaluation each run’s loss on the text it trained on, against the text held back, was: {inWords(bySize.map(({ run, last }) => `${sizeName(run)} ${last!.train_loss!.toFixed(3)} against ${last!.val_loss.toFixed(3)}`))}. A loss far lower on the training text than on the held-back text means the run fitted the text it trained on more closely than text it had not seen. These are short runs on one small sample: they show how these runs did, not how a model’s size changes its loss in general.</p>;
}

/** A bench recorded on the owner's Mac, shown as an example with its machine, date and load. */
function RecordedBenchView({ entry }: { entry: RecordedBenchEntry }) {
  const { machine } = recorded;
  const load = loadRange(entry);
  const cores = machine.cpu_count;
  const busy = cores !== null && load.low > cores;
  const runs = entry.bench.runs.map(run => recorded.training.find(row => row.run_id === run.run_id));
  return <>
    <section className="edge-section edge-recorded" aria-labelledby="edge-recorded-heading">
      <h2 id="edge-recorded-heading">Recorded on {machine.label}, {longDate(recorded.recorded_on)}</h2>
      <p>This is not your bench. It was made on {machine.label} ({machine.platform === "darwin" ? "macOS" : machine.platform}, {machine.machine}{cores ? `, ${formatCount(cores)} processor cores` : ""}, Python {machine.python}, PyTorch {machine.torch}) through the lab’s own routes, from {madeFrom(runs)} on the built-in sample with the character tokeniser, with the Train screen’s defaults. Its runs are not in this lab, so nothing here can be run again from this page.</p>
      <p><strong>{busy ? "The machine was busy." : "Read the load beside the times."}</strong> Its <GlossaryTerm term="Load average">load average</GlossaryTerm> over one minute was {entry.load_before[0]} when the bench started and {entry.load_after[0]} when it ended, and between {load.low} and {load.high} across its processes{cores ? `, on ${formatCount(cores)} cores` : ""}{busy ? ": more work was waiting to run than the processor could do at once, because other programs were running" : ""}. Every time below was taken under that load. They are not this computer’s best times, and this record does not say how much faster a quiet machine would be. Sizes, losses and agreement do not depend on the load.</p>
      <WhatTheRunsWere runs={runs} />
      <p>Measured: each variant’s file size, quality against the 32-bit model, cold start, first token, later tokens a second and memory{entry.device === "mps" ? ", here on the Mac’s graphics processor (quality is always measured on the CPU)" : ", on the CPU at one thread"}. Not measured: the network, a phone or any other device, other people’s requests, and a quiet machine.</p>
    </section>
    <BenchView data={entry.bench} overview={undefined} confirmedPrivate={false} recordedVocab={recorded.vocab[entry.bench.runs[0]!.run_id]}
      sizes={recordedSizes(entry)} />
    {entry.device === "cpu" && recorded.ollama && <section className="edge-section" aria-labelledby="edge-recorded-ollama-heading">
      <h2 id="edge-recorded-ollama-heading">The Ollama reference, recorded the same day</h2>
      <p>One reply from {recorded.ollama.request.model} in the local Ollama, prompt “{recorded.ollama.request.prompt}”, timed once on {machine.label} on {longDate(recorded.ollama.recorded_on)}, with a load average of {recorded.ollama.load_before[0]} before and {recorded.ollama.load_after[0]} after. One reply is one measurement. Its figures are Ollama’s own; there is no quality figure, since its tokeniser and text are not your GPT’s. It is another model, run by another program in another number format{recorded.ollama.load_before[0]! > load.high ? ", under a higher load than the bench" : ""}, so its figures are not a speed comparison with the GPT’s above.</p>
      <ReferenceFigures reply={recorded.ollama.reply} />
    </section>}
  </>;
}

/** `sizes`: for a recorded bench, each run's size as the record names it ("Small"), so its runs read by size. */
function BenchView({ data, overview, confirmedPrivate, recordedVocab, sizes }: { data: Bench; overview: EdgeOverview | undefined; confirmedPrivate: boolean; recordedVocab?: VocabToken[]; sizes?: (string | null)[] }) {
  const isRecorded = recordedVocab !== undefined;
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
        {runName(index, sizes)}: {isRecorded ? `run ${run.run_id}` : <Link to={`/runs/${run.run_id}`}>run {run.run_id}</Link>}, step {formatCount(run.step)}, {formatCount(run.parameters)} <GlossaryTerm term="Parameter">parameters</GlossaryTerm>; its {run.original_kind} is {formatBytes(run.original_file_bytes)}{isRecorded ? " (a run in the lab that made this record, not in this one)" : overview && !known.has(run.run_id) ? ". This run is no longer in the lab; the bench still opens" : ""}.
      </li>)}</ul>
    </section>
    {!isRecorded && <WorkedExample bench={data} />}
    <ColdStartLadder bench={data} />
    <VariantSpeed bench={data} />
    <VariantQuality bench={data} recordedVocab={recordedVocab} />
    <SizeAgainstQuality bench={data} sizes={sizes} />
    <NearOrFar bench={data} confirmedPrivate={confirmedPrivate} recorded={isRecorded} />
    <ReadIt bench={data} recorded={isRecorded} />
  </div>;
}

export function EdgeScreen() {
  const [search, setSearch] = useSearchParams();
  const client = useQueryClient();
  const overview = useQuery(overviewQuery);
  const benches = useQuery(benchesQuery);
  const asked = search.get("bench");
  const examples = recorded.benches.map((entry, index) => ({ key: recordedKey(index), entry }));
  const example = examples.find(item => item.key === asked);
  // A bench of the person's own comes first; with none saved, the recorded example opens.
  const chosen = example ? undefined : benches.data?.find(summary => summary.id === asked) ?? benches.data?.[0];
  const shown = example ?? (benches.isSuccess && !chosen ? examples[0] : undefined);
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
          : <>
            {!benches.data.length && <Empty title="No bench saved yet" hint={examples.length
              ? "Start one above: every figure in it will be measured on this computer from a GPT you trained. Until then, a bench recorded on the owner’s Mac is open below, labelled as such."
              : "Start one above: every figure in it will be measured on this computer from a GPT you trained."} />}
            {(benches.data.length > 0 || examples.length > 0) && <Explained id="edge.benches.bench">{control => <label className="edge-picker">Saved bench<select {...control} value={shown?.key ?? chosen?.id ?? ""} onChange={event => open(event.target.value)}>
              {benches.data.length > 0 && <optgroup label="Your benches">{benches.data.map(summary => <option key={summary.id} value={summary.id}>{benchLabel(summary)}</option>)}</optgroup>}
              {examples.length > 0 && <optgroup label="Recorded examples">{examples.map(item => <option key={item.key} value={item.key}>{recordedLabel(item.entry)}</option>)}</optgroup>}
            </select></label>}</Explained>}
          </>}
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
      {shown ? <RecordedBenchView key={shown.key} entry={shown.entry} />
        : chosen && <SavedBench key={chosen.id} summary={chosen} overview={overview.data} />}
      <OllamaReference />
    </div>
  </Page>;
}
