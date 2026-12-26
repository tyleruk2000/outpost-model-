import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import { Explained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart } from "../../components/LineChart";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { savedSteps } from "../explore/index.state";
import { figure, percent, useClassicJob, visible, type ClusterResult, type Clustered, type Limits } from "./api";
import { JobStatus } from "./JobStatus";
import { Scatter } from "./Scatter";
import { formatCount } from "../../components/format";
import { countNumber } from "../../components/partNumbers";

function ClusterMap({ result, title, width }: { result: Clustered; title: string; width: number }) {
  const sizes = result.clusters.map(c => `cluster ${c.index + 1}: ${c.size} ${c.size === 1 ? "token" : "tokens"}`).join(", ");
  return <div className="classic-cluster-map">
    <h3>{title}</h3>
    <Scatter hideAxes xLabel="First principal direction" yLabel="Second principal direction"
      summary={`${title}: ${result.points.length} tokens drawn as dots coloured by their cluster, with each cluster's centre numbered. ${sizes}.`}
      dots={[...result.points.map(p => ({ x: p.x, y: p.y, series: p.cluster + 1, label: `${visible(p.text)} · cluster ${p.cluster + 1}` })),
        ...result.centres.map((c, j) => ({ x: c.x, y: c.y, series: j + 1, large: true, label: countNumber(j) }))]} />
    <p className="classic-caption">Each row has {width} numbers; this picture squashes them onto the two directions along which they spread most (principal component analysis), which hold {percent(result.projection_share)} of the spread. Dots that look close here may be far apart in the full space. Inertia {figure(result.inertia)} after {result.iterations} rounds of assign-and-move.</p>
    <ol className="classic-clusters">{result.clusters.map(c => <li key={c.index}>
      <span className="classic-swatch" style={{ ["--dot" as string]: `var(--series-${c.index + 1})` }} aria-hidden="true" />
      <strong>Cluster {c.index + 1}</strong> · {c.size} {c.size === 1 ? "token" : "tokens"} · nearest the centre first: {c.pieces.map(p => <code key={p.id}>{visible(p.text)}</code>)}
    </li>)}</ol>
  </div>;
}

/** k-means on a saved GPT step's token embedding rows, beside the same on its untrained rows. */
export function ClustersTab({ limits }: { limits: Limits }) {
  const runs = useQuery(readOnlyRunsQuery);
  const job = useClassicJob<ClusterResult>();
  const [runId, setRunId] = useState("");
  const [step, setStep] = useState<number>();
  const [k, setK] = useState(4);
  const gpts = (runs.data ?? []).filter(r => r.kind === "gpt" && savedSteps(r).length);
  const run = gpts.find(r => r.id === runId) ?? gpts[0];
  const steps = run ? savedSteps(run) : [];
  const chosen = step !== undefined && steps.includes(step) ? step : steps.at(-1);
  const result = job.status?.state === "completed" ? job.status.result : undefined;
  function start() {
    if (!run || chosen === undefined) return;
    void job.start("/api/classic/clusters", { run_id: run.id, step: chosen, k });
  }
  return <section className="classic-section" aria-labelledby="classic-clusters-heading">
    <h2 id="classic-clusters-heading">k-means clustering on a GPT’s embedding rows</h2>
    <p>Clustering has no answers to learn from: it only groups rows that are close together. Here each row is one vocabulary token’s <GlossaryTerm term="Embedding">embedding</GlossaryTerm>, the list of numbers a saved GPT learned for it. <GlossaryTerm term="K-means clustering">k-means</GlossaryTerm> picks k starting centres spread out among the rows (k-means++), then repeats two steps until nothing changes: give every row to its nearest centre, and move each centre to the average of its rows. <GlossaryTerm term="Inertia (k-means)">Inertia</GlossaryTerm>, the sum of squared distances from rows to their centres, never rises from one round to the next.</p>
    {runs.isError ? <ErrorState error={runs.error} retry={() => void runs.refetch()} /> : runs.isPending ? <Loading label="Loading GPT runs" /> : !gpts.length
      ? <Empty title="No saved GPT step yet" hint="Clustering reads the embedding rows of a GPT the lab trained. Train a Tiny GPT first; its first saved step is ready within seconds." action={<Link className="button" to="/train">Open Train</Link>} />
      : <form className="classic-form" onSubmit={e => { e.preventDefault(); start(); }}>
        <fieldset disabled={job.busy} className="classic-fields"><legend>Embedding rows</legend>
          <Explained id="classic.clusters.run">{control => <label>GPT run<select {...control} value={run!.id} onChange={e => { setRunId(e.target.value); setStep(undefined); }}>
            {gpts.map(r => <option key={r.id} value={r.id}>{r.id}{r.experiment ? " · " + r.experiment.name : ""}</option>)}</select></label>}</Explained>
          <Explained id="classic.clusters.step">{control => <label>Saved step<select {...control} value={chosen} onChange={e => setStep(Number(e.target.value))}>
            {steps.map(s => <option key={s} value={s}>{s}</option>)}</select></label>}</Explained>
          <Explained id="classic.clusters.k">{control => <label>Clusters (k)<select {...control} value={k} onChange={e => setK(Number(e.target.value))}>
            {Array.from({ length: limits.max_k - 1 }, (_, i) => i + 2).map(v => <option key={v} value={v}>{v}</option>)}</select></label>}</Explained>
        </fieldset>
        <div className="classic-actions">
          <Explained action="classic.clusters.start">{control => <button {...control} className="button button--primary" disabled={job.busy}>Group the embedding rows</button>}</Explained>
          {job.busy && <Explained action="classic.clusters.cancel">{control => <button {...control} type="button" className="button" disabled={!job.jobId} onClick={job.cancel}>Stop grouping</button>}</Explained>}
        </div>
        <JobStatus job={job} retry={start} />
      </form>}
    {result && <div className="classic-results">
      <p>Run <Link to={`/runs/${result.run_id}`}>{result.run_id}</Link>, step {result.step}: {formatCount(result.rows)} rows of {result.width} numbers each.</p>
      <LineChart series={[
        { name: `Step ${result.step}`, points: result.trained.curve.map(p => ({ x: p.k, y: p.inertia })), dots: true },
        ...(result.untrained ? [{ name: "Step 0 (untrained)", points: result.untrained.curve.map(p => ({ x: p.k, y: p.inertia })), dots: true, colour: 2 }] : []),
      ]} xLabel="Clusters (k)" yLabel="Inertia" height={220} formatY={v => figure(v, 3)} selectedX={result.trained.k} />
      <p className="classic-caption">More clusters usually lower inertia, so the curve alone cannot pick k; a bend where it stops falling quickly is a common hint. Each k gets one start, so a larger k can settle in a worse grouping and sit higher. The two lines are on the same scale only if training did not change the rows’ overall size; compare their shapes.</p>
      <div className="classic-pair">
        <ClusterMap width={result.width} result={result.trained} title={`Step ${result.step}, ${result.trained.k} clusters`} />
        {result.untrained ? <ClusterMap width={result.width} result={result.untrained} title={`Step 0 (before training), ${result.untrained.k} clusters`} />
          : <p>No untrained comparison: {result.untrained_missing}</p>}
      </div>
      <p>What a cluster “means” is your reading, not something the lab measured. Tokens may group because training placed them alike (spaces and punctuation, vowels, frequent tokens), or by chance, as the step 0 rows, which are random numbers, show. A cluster is not proof that the model understands anything.</p>
    </div>}
    <ExplainPanel topic="classic_kmeans" />
  </section>;
}
