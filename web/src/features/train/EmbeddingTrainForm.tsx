import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import { runsQuery } from "../../api/queries";
import type { KindInfo, SettingField } from "../../api/types";
import { formatCount } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { catalogueKey, corpusApi, volatileReads, type Detail } from "../embeddings/api";
import { prepareEvidencePath } from "../embeddings/evidenceLinks";
import { passageTitle, SplitChart } from "../embeddings/Passages";
import { FitSummary } from "../embeddings/FitSummary";
import { EvidenceText, GradeLabel } from "../embeddings/Grades";
import { locationsQuery } from "../../api/locationQueries";
import { useDebounced } from "../../components/useDebounced";
import { parseField } from "./form";
import { ControlHelp, useExplained } from "../../components/ControlHelp";
import { trainControlId } from "../../content/controls";
import { estimateQuery } from "../../api/trainQueries";
import type { EncoderAdmission } from "./EncoderAdmission";
import { DiskEstimateLine, MemoryEstimate } from "./MemoryEstimate";
import { ordinal, queuePlace, shortId } from "./queue";
import { SettingRow } from "./SettingRow";
import "../embeddings/corpus.css";
import "../embeddings/scratch.css";

const fixed = new Set(["pair_bundle_id", "preset", "device"]);
const fieldType = (field: SettingField): SettingField["type"] => {
  if (field.type === "integer") return "int";
  if (field.type === "number") return "float";
  return field.type;
};

export function EmbeddingTrainForm({ kind, bundleId, selectBundle, admission }: {
  kind: KindInfo; bundleId: string; selectBundle: (id: string) => void; admission: EncoderAdmission;
}) {
  const bundleHelp = useId();
  const catalogue = useInfiniteQuery({ ...volatileReads, queryKey: catalogueKey,
    queryFn: ({ pageParam, signal }) => corpusApi.list(pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: page => page.next_after });
  const detail = useQuery({ ...volatileReads, queryKey: ["embedding-bundle", bundleId],
    queryFn: ({ signal }) => corpusApi.detail(bundleId, signal), enabled: !!bundleId });
  const bundles = catalogue.data?.pages.flatMap(page => page.items) ?? [];
  return <section className="corpus corpus-panel scratch-train" aria-labelledby="scratch-train-title">
    <h2 id="scratch-train-title" className="corpus-heading">Train an embedding model from scratch</h2>
    <p>This embedding model is a scratch encoder. It turns each question or passage into a list of numbers. Search compares those lists to rank passages for a question.</p>
    <div className="corpus-fields">
      <label>Saved corpus
        <select value={bundleId} aria-describedby={bundleHelp} data-explain="train.embedding.pair_bundle_id" onChange={event => selectBundle(event.target.value)}>
          <option value="">Choose a prepared corpus</option>
          {bundleId && !bundles.some(bundle => bundle.bundle_id === bundleId) &&
            <option value={bundleId}>{detail.data?.label ?? bundleId}</option>}
          {bundles.map(bundle => <option key={bundle.bundle_id} value={bundle.bundle_id}>
            {bundle.label} · {bundle.counts.eligible_training_queries} eligible{bundle.private ? " · Private" : ""}
          </option>)}
        </select>
      </label>
    </div>
    <ControlHelp id="train.embedding.pair_bundle_id" describedId={bundleHelp} />
    {catalogue.isPending && <Loading label="Loading prepared corpora" />}
    {catalogue.isError && <ErrorState error={catalogue.error} retry={() => void (catalogue.isFetchNextPageError ? catalogue.fetchNextPage() : catalogue.refetch())} />}
    {catalogue.hasNextPage && !catalogue.isFetchNextPageError && <button type="button" className="button" data-no-explain="paging"
      disabled={catalogue.isFetchingNextPage} onClick={() => void catalogue.fetchNextPage()}>Load more corpora</button>}
    {!bundleId && <Empty title="Choose prepared evidence"
      hint="Open the authored notes in Embeddings Prepare, or prepare your own passages, questions and grades."
      action={<Link to="/embeddings">Open the field-station example</Link>} />}
    {!!bundleId && detail.isPending && <Loading label="Checking the selected corpus" />}
    {detail.isError && <><ErrorState error={detail.error} retry={() => void detail.refetch()} />
      <Link to="/embeddings">Choose a saved corpus in Prepare</Link></>}
    {detail.data && <ScratchAdmission key={detail.data.bundle_id} kind={kind} bundle={detail.data}
      changingCorpus={detail.isError || detail.isFetching} admission={admission} />}
    {bundleId ? <details>
      <summary>See the field-station example and how training works</summary>
      <EmbeddingTrainingLesson />
    </details> : <EmbeddingTrainingLesson />}
  </section>;
}

function EmbeddingTrainingLesson() {
  return <div className="corpus-stack">
    <p><strong>Field-station example.</strong> A technician asks how to fill the brine pump before powering it. The manual calls this “priming”. A useful search should find the instruction even when the words differ.</p>
    <LearningFlow label="How the technician finds a passage" steps={[
      { visual: "save", label: "Prepare the manuals", detail: "Split the documents into passages. Run each passage through the encoder and save the numbers as stored passage vectors.", why: "The search can look up those numbers for each new question." },
      { visual: "text", label: "Ask a question", detail: "Use the same saved encoder to turn the whole question into a vector, a list of numbers.", why: "The two sets of numbers need to come from the same calculation." },
      { visual: "scores", label: "Rank the passages", detail: "Compare the question vector with every stored passage vector. Put the closest matches first.", why: "The technician can read the original passages, including their sources." },
      { visual: "chat", label: "Read or build an answer", detail: "The retrieved passages can become evidence for an optional answer-writing model.", why: "The encoder supplies numbers for search. A separate model writes a reply." },
    ]} />
    <p>A search service can reuse an index of stored passage vectors. In the lab, Knowledge calculates the passage vectors for the snapshot you search.</p>
    <LearningFlow label="What training does" steps={[
      { visual: "save", label: "Start with new weights", detail: "Choose the small model and starting seed. Fit a fixed character table to Train text.", why: "You can inspect the same starting point again." },
      { visual: "compare", label: "Score one labelled question", detail: "Use saved grades to compare its useful passages and permitted unrelated alternatives.", why: "Unjudged passages give no reliable example of an unrelated answer." },
      { visual: "adjust", label: "Change the weights", detail: "Turn scores for permitted passages into shares that total 100%. A larger combined share on known useful passages lowers the loss.", why: "A gradient guides the weight change. These shares describe the training comparison." },
      { visual: "record", label: "Check a held-back question", detail: "Rank the same candidates at two saved updates and read the passages with known grades.", why: "Practice can improve one question and still leave a new one unchanged or worse." },
    ]} />
    <details>
      <summary>Why start this encoder from scratch?</summary>
      <p>This small CPU example lets you see the starting weights, exact text and every part of an update. Its short inputs and few labelled questions limit what it can learn.</p>
      <p>A pretrained encoder starts with weights learned elsewhere. Try one as a baseline for real document search. Adapting it takes task examples, compute and another check on held-back questions. Keep its matching tokeniser and rebuild stored passage vectors when you switch weights.</p>
      <Link to="/guides/embedding-training#follow-the-same-calculation-outside-the-app">Run the same encoder in the terminal</Link>
    </details>
  </div>;
}

function ScratchAdmission({ kind, bundle, changingCorpus, admission }: {
  kind: KindInfo; bundle: Detail; changingCorpus: boolean; admission: EncoderAdmission;
}) {
  const prefix = useId();
  const fields = kind.settings.fields.filter(field => !fixed.has(field.name)).map(field => ({
    ...field, type: fieldType(field),
    ...(field.name === "seed" ? { max: Math.min(field.max ?? Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER) } : {}),
  }));
  const [values, setValues] = useState<Record<string, string>>(() => Object.fromEntries(fields.map(field =>
    [field.name, String(field.default ?? kind.settings.presets.tiny?.[field.name] ?? "")])));
  const runs = useQuery(runsQuery);
  const locations = useQuery(locationsQuery);
  const locationId = values.checkpoint_location_id ?? "local";
  const location = locations.data?.locations.find(item => item.id === locationId);
  const placementReady = locationId === "local" || location?.connected === true;
  const config: Record<string, unknown> = { preset: "tiny", device: "cpu", ...kind.settings.presets.tiny, pair_bundle_id: bundle.bundle_id };
  const problems: Record<string, string> = {};
  for (const field of fields) {
    // Registered folder IDs use the existing named-location picker.
    if (field.name === "checkpoint_location_id") {
      config[field.name] = locationId;
      continue;
    }
    const parsed = parseField({ ...field, type: field.type === "string" ? "text" : field.type }, values[field.name] ?? "");
    if (!parsed.ok) problems[field.name] = parsed.problem;
    else config[field.name] = parsed.value;
  }
  const eligible = bundle.counts.eligible_training_queries;
  const valid = eligible > 0 && !Object.keys(problems).length && placementReady && !changingCorpus;
  const encoded = valid ? JSON.stringify(config) : null;
  const settled = useDebounced(encoded, 250);
  const estimate = useQuery({ ...estimateQuery(kind.id, JSON.parse(settled ?? "{}") as Record<string, unknown>),
    ...volatileReads, staleTime: 0, enabled: !!encoded && settled === encoded });
  const pending = admission.pending;
  const canStart = valid && !admission.blocked;
  const { ahead, waiting } = queuePlace(runs.data);
  const shape = kind.settings.architecture;
  const startHelp = useExplained("train.encoder.start_scratch", "action");

  return <>
    <SplitChart splits={bundle.splits} />
    <p><strong>{eligible} eligible {eligible === 1 ? "training question" : "training questions"}</strong>. The lab uses a useful answer and an explicitly unrelated Train passage from another family. Held-back questions stay out of the updates.</p>
    <Link to={prepareEvidencePath(bundle.bundle_id)}>Review preparation and saved grades</Link>
    <p>The fixed character table assigns IDs to tokens from Train text. Inside the encoder, each ID looks up a learned row of numbers. Search stores the separate vector for a whole passage, calculated from those rows.</p>
    <Link to="/guides/embedding-training#1-start-with-the-actual-text-the-model-will-read">Find the fixed IDs in a saved run’s Inspect view</Link>
    {eligible > 0 ? <TrainingPrediction bundleId={bundle.bundle_id} /> :
      <Empty title="This corpus has no eligible training questions" hint="Choose a labelled corpus with at least one eligible Train question." />}
    <form className="corpus-stack" onSubmit={event => {
      event.preventDefault();
      if (canStart) void admission.start({ id: bundle.bundle_id, label: bundle.label, config });
    }}>
      <div className="scratch-facts">
        <div><strong>Tiny · CPU</strong><span>{shape ? `${shape.n_layer} layer · ${shape.n_head} attention heads · ${shape.n_embd} coordinates` : "Scratch encoder"}</span>
          {shape && <span>Up to {shape.block_size} tokens per text · feed-forward width {shape.mlp_width}</span>}</div>
        <div><strong>{String(config.steps ?? "—")} updates</strong><span>Save the starting weights and every {String(config.checkpoint_interval ?? "configured")} updates.</span></div>
      </div>
      <details>
        <summary>Training settings</summary>
        <p className="field__help">Start with the shown Tiny CPU settings. <Link to="/guides/embedding-training#6-turn-scores-into-a-penalty-then-change-the-weights">Follow the exact loss calculation</Link> to see how a setting changes an update.</p>
        {fields.map(field => {
          const inputId = `${prefix}-${field.name}`;
          const problem = problems[field.name];
          const value = values[field.name] ?? "";
          const control = { id: inputId, disabled: pending, "aria-invalid": !!problem,
            "aria-describedby": problem ? `${inputId}-help ${inputId}-problem` : `${inputId}-help`,
            onChange: (event: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
              setValues(current => ({ ...current, [field.name]: event.target.value }));
              if (admission.state.status === "refused") admission.clear();
            } };
          return <SettingRow key={field.name} kind="embedding" field={field} inputId={inputId} helpId={`${inputId}-help`} problemId={`${inputId}-problem`} problem={problem}>
            {field.name === "checkpoint_location_id" ? <>
              <select {...control} data-explain={trainControlId("embedding", field.name)} value={locationId}>
                <option value="local">Lab data folder</option>
                {locationId !== "local" && !location && <option value={locationId} disabled>Selected location unavailable</option>}
                {locations.data?.locations.filter(item => item.id !== "local").map(item => <option key={item.id} value={item.id}
                  disabled={!item.connected}>{item.name}{item.connected ? "" : " (disconnected)"}</option>)}
              </select>
              {locations.isPending && <Loading label="Checking storage locations" />}
              {locations.isError && <ErrorState error={locations.error} retry={() => void locations.refetch()} />}
              <Link to="/storage">Manage storage locations</Link>
            </> : <input {...control} data-explain={trainControlId("embedding", field.name)} value={value} inputMode={field.type === "int" ? "numeric" : "decimal"} />}
          </SettingRow>;
        })}
      </details>
      {settled === encoded && !!encoded && estimate.isFetching && <Loading label="Fitting the training character table and estimating storage" />}
      {settled === encoded && !!encoded && estimate.isError && <ErrorState error={estimate.error} retry={() => void estimate.refetch()} />}
      {settled === encoded && !!encoded && estimate.data && <div className="corpus-stack scratch-inset">
        <strong>Fitted input and model estimate</strong>
        {estimate.data.embedding_input_evidence && <FitSummary evidence={estimate.data.embedding_input_evidence} />}
        {estimate.data.parameters !== null && <p>{formatCount(estimate.data.parameters)} adjustable numbers.</p>}
        {estimate.data.memory ? <MemoryEstimate memory={estimate.data.memory} disk={estimate.data.disk} kind="embedding" /> : (
          <>
            <p className="estimate__note">A memory breakdown is unavailable for these settings.</p>
            {estimate.data.disk && <DiskEstimateLine disk={estimate.data.disk} kind="embedding" />}
          </>
        )}
      </div>}
      <div className="corpus-actions">
        <button type="submit" className="button button--primary" disabled={!canStart}
          data-action="train.encoder.start_scratch" aria-describedby={startHelp.help.describedId}>
          {pending ? "Asking the queue…" : ahead ? "Add encoder to the queue" : "Start encoder training"}
        </button>
        <ControlHelp {...startHelp.help} />
        {ahead && <p>Would be {ordinal(waiting.length + 1)} in the queue, after <Link to={`/runs/${ahead.id}`}>run {shortId(ahead)}</Link>.</p>}
      </div>

    </form>
  </>;
}

function TrainingPrediction({ bundleId }: { bundleId: string }) {
  const questionHelp = useId();
  const question = useExplained("train.encoder.training_question");
  const list = useQuery({ ...volatileReads, queryKey: ["encoder-training-question-list", bundleId],
    queryFn: ({ signal }) => corpusApi.questions(bundleId, "train", null, signal) });
  const examples = list.data?.items.filter(item => item.use === "train_example") ?? [];
  const first = examples.find(item => item.id === "prime-brine-pump") ?? examples[0];
  const [selection, setSelection] = useState("");
  const selected = selection || first?.id || "";
  const query = useQuery({ ...volatileReads, queryKey: ["embedding-question", bundleId, selected],
    queryFn: ({ signal }) => corpusApi.question(bundleId, selected, signal), enabled: !!selected });
  const answers = query.data?.inventory_passages.filter(item => query.data?.eligible_positive_ids.includes(item.id)).slice(0, 2) ?? [];
  const negative = query.data?.inventory_passages.find(item => query.data?.eligible_negative_ids.includes(item.id));
  const candidates = negative ? [...answers, negative] : answers;
  return <section className="corpus-stack scratch-inset" aria-label="Make a prediction">
    <h3>Make a prediction</h3>
    <p>Read the saved question and choose which passage you would return. The grades show which passages can guide this model’s weight updates.</p>
    {list.isPending && <Loading label="Finding a graded training question" />}
    {list.isError && <ErrorState error={list.error} retry={() => void list.refetch()} />}
    {list.isSuccess && !examples.length && <p>Open the saved questions to see the evidence available for this corpus.</p>}
    {!!examples.length && <><label>Training question<select value={selected} data-explain="train.encoder.training_question" aria-describedby={`${question.help.describedId} ${questionHelp}`} onChange={event => setSelection(event.target.value)}>
      {examples.map(item => <option key={item.id} value={item.id}>{item.text}</option>)}
    </select></label>
      <p className="field__help" id={questionHelp}>Choose a question to read its saved passage grades. The run uses the corpus’s eligible training questions.</p>
      <ControlHelp {...question.help} /></>}
    {selected && query.isPending && <Loading label="Reading the saved grades" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {!!candidates.length && <TableScroll label="Passages and grades for this training question">
      <table className="data-table scratch-training-examples">
        <caption>Passages and grades for this training question</caption>
        <thead><tr><th scope="col">Source passage</th><th scope="col">Training role and saved grade</th></tr></thead>
        <tbody>{candidates.map(item => {
          const judgement = query.data?.judgements.find(row => row.passage_id === item.id);
          return <tr key={item.id}><th scope="row">
            <Link to={prepareEvidencePath(bundleId, { question: selected, passage: item.id })}>{passageTitle(item)}</Link>
            <p>{item.preview}</p>
          </th><td>
            <p><strong>{item.id === negative?.id ? "Reviewed unrelated passage" : "Useful answer"}</strong></p>
            <GradeLabel grade={judgement?.grade} />
            {judgement && <p><EvidenceText evidence={judgement.source} /></p>}
          </td></tr>;
        })}</tbody>
      </table>
    </TableScroll>}
    {query.data && <details><summary>Check the saved reasoning</summary>
      <p>Each usable answer is a positive example. An ungraded passage has no recorded decision, so it cannot supply a negative example.</p>
      {negative && <p>The example includes one permitted unrelated passage from a different Train family.</p>}
    </details>}
  </section>;
}
