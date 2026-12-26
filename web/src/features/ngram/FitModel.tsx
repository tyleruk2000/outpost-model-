import { useEffect, useId, useRef, useState } from "react";
import { FieldProblem, describedBy } from "../../components/GenerationSettings";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { LearningFlow } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { ReadyDatasetOption, UnavailableDatasets } from "../../components/DatasetPickerOptions";
import { datasetIsUsable, datasetsQuery } from "../../api/datasetQueries";
import { locationsQuery } from "../../api/locationQueries";
import { tokenisersQuery, typeLabel } from "../../api/tokeniserQueries";
import { JobProgress, useJob } from "./JobProgress";
import type { Limits } from "./api";
import { formatCount } from "../../components/format";

export function FitModel({ limits, onSaved }: { limits: Limits; onSaved: (id: string) => void }) {
  const datasets = useQuery(datasetsQuery);
  const tokenisers = useQuery(tokenisersQuery);
  const locations = useQuery(locationsQuery);
  const [datasetChoice, setDataset] = useState("");
  const [tokenChoice, setToken] = useState("");
  const [location, setLocation] = useState("local");
  const [order, setOrder] = useState("2");
  const [alpha, setAlpha] = useState("1");
  // The server takes only an amount above 0 (routes.py FitRequest alpha, gt=0), so the page says so as it is typed.
  const alphaTooSmall = alpha.trim() !== "" && Number.isFinite(Number(alpha)) && Number(alpha) <= 0;
  const alphaProblem = useId();
  const job = useJob<{ model_id: string }>();
  const completed = useRef("");
  const afterFit = useRef(onSaved);
  const ready = datasets.data?.filter(datasetIsUsable) ?? [];
  const dataset = ready.find(d => d.id === datasetChoice) ?? ready[0];
  const choices = tokenisers.data?.filter(t => t.dataset_id === dataset?.id) ?? [];
  const available = (t: typeof choices[number]) => t.status === "ready" && t.vocab_size <= limits.max_vocab_size;
  const token = choices.find(t => t.id === tokenChoice && available(t)) ?? choices.find(available);
  const placeReady = location === "local" || locations.data?.locations.some(l => l.id === location && l.connected);
  const queries = [datasets, tokenisers, locations];
  const failure = queries.find(q => q.isError);
  const canFit = dataset && token && placeReady && Number(alpha) > 0 && Number.isFinite(Number(alpha) * token.vocab_size);
  const saved = job.status?.state === "completed" ? job.status.result?.model_id : undefined;
  useEffect(() => {
    if (saved && completed.current !== saved) {
      completed.current = saved;
      afterFit.current(saved);
    }
  }, [saved]);
  function fit() {
    if (!canFit) return;
    afterFit.current = onSaved;
    void job.start("/api/ngram/fit", { dataset_id: dataset.id, tokeniser_id: token.id, token_location_id: location, order: Number(order), alpha: Number(alpha) });
  }
  return <section className="ngram-section" aria-labelledby="fit-heading">
    <h2 id="fit-heading">Fit a count table</h2>
    <LearningFlow label="What fitting saves" steps={[
      { label: "Read the training text", detail: "The fixed tokeniser turns the complete training split into an ordered stream of token IDs.",
        why: "Keeping the tokens in order preserves which ones actually followed each other." },
      { label: "Move one token along", detail: "At each position, look back one token for a bigram or up to two for a trigram. The name includes the next token.",
        why: "Overlapping examples count too. In the sequence of IDs 4, 4, 4, the pair 4, 4 appears twice." },
      { label: "Add one to the count", detail: "Each history has a row. Add one beside the token that actually followed it. Save those rows and the tokeniser.",
        why: "The model uses these counts to estimate which token is likely to come after this history." },
    ]} />
    <p>The lab makes one pass on the CPU. Blank lines between documents are ordinary tokens, so a history can cross a document boundary. The validation text stays separate for scoring later.</p>
    <p><Link to="/guides/concepts-ngram-baseline#reproduce-outside-the-app">Fit a count table in the terminal</Link> with the worked dataset and check the saved counts and held-back score.</p>
    {failure ? <ErrorState error={failure.error} retry={() => void failure.refetch()} /> : queries.some(q => q.isPending) ? <Loading label="Loading fit inputs" /> : <>
      {ready.length === 0 && <Empty title="No ready datasets" hint="Make a dataset from the built-in sample or reconnect its source." action={<Link to="/datasets">Open Datasets</Link>} />}
      <UnavailableDatasets items={datasets.data!.filter(d => !datasetIsUsable(d))} hasReady={!!ready.length} />
      {choices.some(t => !!t.error) && <p>{choices.filter(t => !!t.error).map(t => <span key={t.id}>Tokeniser {t.id}: {t.error!.message} {t.error!.hint} </span>)}</p>}
      {dataset && <form onSubmit={e => { e.preventDefault(); fit(); }}>
        <fieldset disabled={job.busy} className="ngram-fields">
          <legend>Training inputs</legend>
          <Explained id="ngram.fit.dataset">{control => <label>Dataset<select {...control} value={dataset.id} onChange={e => { setDataset(e.target.value); setToken(""); }}>
            {ready.map(d => <ReadyDatasetOption key={d.id} item={d} />)}
          </select></label>}</Explained>
          <Explained id="ngram.fit.tokeniser">{control => <label>Tokeniser<select {...control} value={token?.id ?? ""} onChange={e => setToken(e.target.value)}>
            {!token && <option value="">No ready tokeniser</option>}
            {choices.map(t => <option key={t.id} value={t.id} disabled={!available(t)}>{typeLabel(t.type)} · {t.vocab_size} tokens · {t.id}{available(t) ? "" : " · " + (t.status === "ready" ? "over vocabulary limit" : t.status)}</option>)}
          </select></label>}</Explained>
          <Explained id="ngram.fit.token_storage">{control => <label>Token storage<select {...control} value={location} onChange={e => setLocation(e.target.value)}>
            <option value="local">Lab data folder</option>
            {locations.data!.locations.filter(l => l.id !== "local").map(l => <option value={l.id} key={l.id} disabled={!l.connected}>{l.name}{!l.connected && " (disconnected)"}</option>)}
          </select></label>}</Explained>
          <Explained id="ngram.fit.order">{control => <label>Model order<select {...control} value={order} onChange={e => setOrder(e.target.value)}>
            <option value="2">Bigram · one preceding token</option><option value="3">Trigram · two preceding tokens</option>
          </select></label>}</Explained>
          <Explained id="ngram.fit.alpha">{control => <><label>Smoothing amount<input {...control} type="number" step="any" required value={alpha} onChange={e => setAlpha(e.target.value)}
            aria-invalid={alphaTooSmall || undefined} aria-describedby={describedBy(control, alphaTooSmall && alphaProblem)} /></label>
            <FieldProblem id={alphaProblem} problem={alphaTooSmall ? "Choose an amount above 0: with 0, a token never seen after a history would get no chance at all, and the lab refuses it." : null} /></>}</Explained>
        </fieldset>
        <p>Each possible next token gets this much added to its count. Start with 1. A larger amount pulls the chances closer together.</p>
        <p><Link to={token ? '/tokenisers/' + token.id : '/tokenisers?dataset=' + dataset.id}>{token ? "Explore the tokeniser" : "Make a ready tokeniser for this dataset"}</Link> · <Link to="/storage">Check storage connections</Link></p>
        <Explained action="ngram.fit.fit">{control => <button {...control} className="button button--primary" disabled={!canFit || job.busy}>Fit counts</button>}</Explained>
      </form>}
    </>}
    <JobProgress job={job} action="fit" retry={canFit ? fit : undefined} />
    <details><summary>How much fits in this lesson?</summary>
      <p>The measured fit limits are {formatCount(limits.max_source_bytes)} bytes of source text, {formatCount(limits.max_training_tokens)} training tokens, {formatCount(limits.max_validation_tokens)} validation tokens and {formatCount(limits.max_vocab_size)} vocabulary entries. A saved model can use up to {formatCount(limits.max_artifact_bytes)} bytes.</p>
      <p>Tokeniser files can use up to {formatCount(limits.max_tokeniser_bytes)} bytes. Each expanded byte-pair token can use {limits.max_token_piece_bytes} bytes, up to {formatCount(limits.max_expanded_token_bytes)} bytes across the vocabulary.</p>
      <p>Fitting needs 104 MiB free in the lab data folder. External token storage needs 8 MiB free there as well. An oversized input is refused before counting. Stopping a fit discards its partial table.</p>
    </details>
    <ExplainPanel topic="ngram_fit" />
  </section>;
}
