import { useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { runOptionLabel, useRecordNames } from "../../components/recordNames";
import { ErrorState, Loading } from "../../components/StateViews";
import { savedSteps } from "../explore/index.state";
import { archiveOffline } from "../../components/ArchiveNotice";
import { JobProgress, useJob } from "./JobProgress";
import { modelPath, number, type Evaluation, type Evidence, type Model, type Policy } from "./api";

const policies: Record<Policy, string> = {
  ngram_short: "N-gram · short history",
  gpt_short: "GPT · same short history",
  gpt_native: "GPT · saved context window",
};
export function Fingerprints({ evidence }: { evidence: Evidence }) {
  return <details><summary>Input fingerprints</summary>
    <p>A fingerprint identifies the exact bytes or ordered tokens used. Changing their contents changes the fingerprint.</p>
    <dl className="ngram-data">{[
      ["Dataset", evidence.dataset_fingerprint], ["Tokeniser bytes", evidence.tokeniser_sha256],
      ["Training text", evidence.splits.train.text_sha256], ["Training token IDs", evidence.splits.train.ids_sha256],
      ["Validation text", evidence.splits.val.text_sha256], ["Validation token IDs", evidence.splits.val.ids_sha256],
    ].map(([label, digest]) => <div key={label}><dt>{label}</dt><dd><code>{digest}</code></dd></div>)}</dl>
  </details>;
}

function Scores({ data }: { data: Evaluation }) {
  const keys = (Object.keys(policies) as Policy[]).filter(key => data.scores[key]);
  return <div className="ngram-result" aria-label="Measured scores">
    <h3>Measured on {data.target_count} held-back targets</h3>
    <p>This check asks whether a fitted model can predict text it was not fitted on. Each target is the next token actually saved in the validation text. The model assigns it a probability; the table turns that probability into a penalty. Smaller penalties mean more probability went to these recorded answers. Reading and scoring them does not update either model.</p>
    <p>Token indices {data.first_index} to {data.last_index} inclusive. Token zero supplies the first history. Every score below uses these same targets in order.</p>
    <p>Target ID fingerprint (SHA-256) <code>{data.target_id_sha256}</code></p>
    {data.reference && <p>Reference GPT run <Link to={'/runs/' + data.reference.run_id}>{data.reference.run_id}</Link>, saved step {data.reference.step}.</p>}
    <p>Each target contributes −ln(the probability assigned to the actual next token). A <GlossaryTerm term="Nat">nat</GlossaryTerm> is the unit of loss when the logarithm is the natural one (base e); one nat is about 1.443 bits. Lower mean loss means the model generally gave the observed tokens more probability. <GlossaryTerm term="Perplexity">Perplexity</GlossaryTerm> is e raised to the mean loss: the number of equally likely choices that would give the same loss. Four equally likely choices give a loss of ln(4), about 1.386 nats per target, and a perplexity of 4.</p>
    <div className="ngram-score-grid">{keys.map(key => {
      const score = data.scores[key]!;
      const perplexity = Math.exp(score.mean_nats_per_target);
      return <article key={key}><h4>{policies[key]}</h4><p>{score.history_rule}</p>
        <p><strong>{number(score.mean_nats_per_target)}</strong> nats per target</p>
        <p>Perplexity {Number.isFinite(perplexity) ? number(perplexity) : `exp(${number(score.mean_nats_per_target)})`}</p>
      </article>;
    })}</div>
    {data.reference && <p>The first two policies allow the same amount of history. The last asks what changes when this GPT can read further back.</p>}
    <p>A short passage can favour a particular pattern. These numbers measure prediction on that passage. Answer quality and factual accuracy need their own tests.</p>
    <details><summary>Per-target examples</summary>
      <ol>{data.examples.map(example => <li key={example.index}>Index {example.index} · target ID {example.target_id}
        <ul>{keys.map(key => <li key={key}>{policies[key]} · {example.history_lengths[key]} preceding tokens · {number(example.losses[key]!)} nats</li>)}</ul>
      </li>)}</ol>
    </details>
    <Fingerprints evidence={data.input_evidence} />
  </div>;
}

/** Compare the recorded catalogue fields only. The service checks the selected file itself on evaluation. */
function unavailable(run: RunInfo, model: Model): string | undefined {
  if (run.kind !== "gpt") return "Choose a GPT run.";
  if (run.checkpoint_operation_pending) return "Pending saved-weight operation. Wait for active saving to finish, then open this run with its original drive connected.";
  if (!savedSteps(run).length) return "Wait for a saved step or train a reference GPT.";
  if (archiveOffline(run)) return "Reconnect the drive holding these weights.";
  if (run.config.use_causal_mask === false) return "Train a reference GPT with causal attention enabled.";
  if (run.config.dataset_id !== model.dataset_id || run.config.tokeniser_id !== model.tokeniser_id) return "Choose the same dataset and tokeniser.";
  const evidence = run.config.input_evidence as Partial<Evidence> | undefined;
  if (!evidence?.splits) return "This run lacks recorded training evidence. Train a new reference GPT.";
  const expected = model.input_evidence;
  const same = evidence.dataset_fingerprint === expected.dataset_fingerprint && evidence.tokeniser_sha256 === expected.tokeniser_sha256 &&
    (["train", "val"] as const).every(split => evidence.splits?.[split]?.ids_sha256 === expected.splits[split].ids_sha256 &&
      evidence.splits[split].text_sha256 === expected.splits[split].text_sha256 && evidence.splits[split].tokens === expected.splits[split].tokens);
  if (!same) return "Recorded inputs differ. Use a GPT trained on this exact version of both splits.";
}
export function HeldBackScores({ model }: { model: Model }) {
  const runs = useQuery(readOnlyRunsQuery);
  const names = useRecordNames();
  const [runId, setRunId] = useState("");
  const [step, setStep] = useState<number>();
  const job = useJob<Evaluation>();
  const pairing = useRef(false);
  const rows = (runs.data ?? []).map(run => ({ run, reason: unavailable(run, model) }));
  const ready = rows.filter(row => !row.reason);
  const run = ready.find(row => row.run.id === runId)?.run ?? ready[0]?.run;
  const steps = run ? savedSteps(run) : [];
  const chosenStep = step !== undefined && steps.includes(step) ? step : steps.at(-1);
  const query = new URLSearchParams({ dataset_id: model.dataset_id, tokeniser_id: model.tokeniser_id, token_location_id: model.token_location_id });
  function score(paired: boolean) {
    if (paired && (!run || chosenStep === undefined)) return;
    pairing.current = paired;
    void job.start(modelPath(model.id) + "/evaluate", { reference: paired ? { run_id: run!.id, step: chosenStep } : null });
  }
  return <section className="ngram-section" aria-labelledby="scores-heading"><h2 id="scores-heading">Held-back scores</h2>
    <p>How much chance did the model give the token that actually came next? The lab reopens the original validation data and scores its first 128 eligible targets, or all eligible targets if fewer. The first token has no preceding history.</p>
    <Explained action="ngram.score.ngram">{control => <p><button {...control} className="button" disabled={job.busy} onClick={() => score(false)}>Score N-gram</button></p>}</Explained>
    <h3>Compare with a saved GPT</h3>
    <p>Choose a GPT trained with the same dataset and tokeniser. The lab checks the original inputs and saved step on each comparison. The charts in Runs sample random batches during training, so their losses answer a different question.</p>
    <p><Link to={'/train?' + query.toString()}>Set up a reference GPT with these inputs</Link>. Choose its settings in Train and start it when ready.</p>
    {runs.isError ? <ErrorState error={runs.error} retry={() => void runs.refetch()} /> : runs.isPending ? <Loading label="Loading reference runs" /> : <>
      {!ready.length && <p>No eligible saved GPT step is available. You can score the N-gram on its own.</p>}
      {rows.some(row => row.reason) && <details><summary>Unavailable GPT runs</summary><ul>
        {rows.filter(row => row.reason).map(({ run: item, reason }) => <li key={item.id}><Link to={'/runs/' + item.id}>{runOptionLabel(item, names)}</Link> · {reason}</li>)}
      </ul></details>}
      {run && <fieldset disabled={job.busy} className="ngram-fields"><legend>Reference weights</legend>
        <Explained id="ngram.score.run">{control => <label>GPT run<select {...control} value={run.id} onChange={e => { setRunId(e.target.value); setStep(undefined); }}>
          {ready.map(({ run: item }) => <option key={item.id} value={item.id}>{runOptionLabel(item, names)}</option>)}</select></label>}</Explained>
        <Explained id="ngram.score.step">{control => <label>Saved step<select {...control} value={chosenStep} onChange={e => setStep(Number(e.target.value))}>
          {steps.map(s => <option key={s} value={s}>{s}</option>)}</select></label>}</Explained>
        <Explained action="ngram.score.compare">{control => <button {...control} className="button" disabled={chosenStep === undefined} onClick={() => score(true)}>Compare on the same targets</button>}</Explained>
      </fieldset>}
    </>}
    <details><summary>Comparison work limits</summary>
      <p>A reference step and its estimated parameter memory must each fit within 256 MiB. A CPU batch holds up to eight windows and two million logit entries and attention entries each. Both GPT policies together are limited to 16 billion estimated multiply-accumulates. If the lab refuses a step, try a Tiny reference GPT with the same inputs.</p>
    </details>
    <JobProgress job={job} action="scoring" retry={() => score(pairing.current)} />
    {job.status?.state === "completed" && job.status.result && <Scores data={job.status.result} />}
    <ExplainPanel topic="ngram_score" />
  </section>;
}
