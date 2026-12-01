import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import { runsQuery } from "../../api/queries";
import type { KindInfo, SettingField } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { formatCount } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { catalogueKey, corpusApi, volatileReads, type Detail } from "../embeddings/api";
import { prepareEvidencePath } from "../embeddings/evidenceLinks";
import { passageTitle, SplitChart } from "../embeddings/Passages";
import { FitSummary } from "../embeddings/FitSummary";
import { locationsQuery } from "../storage/locations";
import { useDebounced } from "../tokenisers/useDebounced";
import { parseField } from "./form";
import { estimateQuery } from "./queries";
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
  const catalogue = useInfiniteQuery({ ...volatileReads, queryKey: catalogueKey,
    queryFn: ({ pageParam, signal }) => corpusApi.list(pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: page => page.next_after });
  const detail = useQuery({ ...volatileReads, queryKey: ["embedding-bundle", bundleId],
    queryFn: ({ signal }) => corpusApi.detail(bundleId, signal), enabled: !!bundleId });
  const bundles = catalogue.data?.pages.flatMap(page => page.items) ?? [];
  return <section className="corpus corpus-panel scratch-train" aria-labelledby="scratch-train-title">
    <h2 id="scratch-train-title" className="corpus-heading">Train a scratch encoder</h2>
    <p>An encoder turns a question or passage into a <strong>vector</strong>, a list of numbers.
      The same encoder reads both. Training changes its weights so known matching passages receive more of the allowed score.</p>
    <LearningFlow label="What training does" steps={[
      { visual: "text", label: "Read both texts", detail: "A question and its candidate passages.", why: "Both sides need numbers we can compare." },
      { visual: "compare", label: "Check the match", detail: "Compare the vectors with saved grades.", why: "The grades tell the model which passages help." },
      { visual: "adjust", label: "Adjust the weights", detail: "Use the error to update the shared encoder.", why: "The next update can favour useful matches." },
    ]} />
    <div className="corpus-fields">
      <label>Saved corpus
        <select value={bundleId} onChange={event => selectBundle(event.target.value)}>
          <option value="">Choose a prepared corpus</option>
          {bundleId && !bundles.some(bundle => bundle.bundle_id === bundleId) &&
            <option value={bundleId}>{detail.data?.label ?? bundleId}</option>}
          {bundles.map(bundle => <option key={bundle.bundle_id} value={bundle.bundle_id}>
            {bundle.label} · {bundle.counts.eligible_training_queries} eligible{bundle.private ? " · Private" : ""}
          </option>)}
        </select>
      </label>
    </div>
    {catalogue.isPending && <Loading label="Loading prepared corpora" />}
    {catalogue.isError && <ErrorState error={catalogue.error} retry={() => void (catalogue.isFetchNextPageError ? catalogue.fetchNextPage() : catalogue.refetch())} />}
    {catalogue.hasNextPage && !catalogue.isFetchNextPageError && <button type="button" className="button"
      disabled={catalogue.isFetchingNextPage} onClick={() => void catalogue.fetchNextPage()}>Load more corpora</button>}
    {!bundleId && <Empty title="Choose prepared evidence"
      hint="The encoder needs a saved corpus with labelled Train questions."
      action={<Link to="/embeddings">Open Embeddings Prepare</Link>} />}
    {!!bundleId && detail.isPending && <Loading label="Checking the selected corpus" />}
    {detail.isError && <><ErrorState error={detail.error} retry={() => void detail.refetch()} />
      <Link to="/embeddings">Choose a saved corpus in Prepare</Link></>}
    {detail.data && <ScratchAdmission key={detail.data.bundle_id} kind={kind} bundle={detail.data}
      changingCorpus={detail.isError || detail.isFetching} admission={admission} />}
  </section>;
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

  return <>
    <SplitChart splits={bundle.splits} />
    <p><strong>{eligible} eligible {eligible === 1 ? "training question" : "training questions"}</strong>. The lab uses a useful answer and an explicitly unrelated Train passage from another family. Held-back questions stay out of the updates.</p>
    <Link to={prepareEvidencePath(bundle.bundle_id)}>Review preparation and saved grades</Link>
    <p>The character table assigns fixed IDs to pieces from Train text. The encoder’s weights determine how those pieces become a vector, and those weights change during training.</p>
    <Link to="/guides/embedding-training#1-start-with-the-actual-text-the-model-will-read">Find the fixed IDs in a saved run’s Inspect view</Link>
    {eligible > 0 ? <TrainingPrediction bundleId={bundle.bundle_id} /> :
      <Empty title="This corpus has no eligible training questions" hint="Choose a labelled corpus with at least one eligible Train question." />}
    <form className="corpus-stack" onSubmit={event => {
      event.preventDefault();
      if (canStart) void admission.start({ id: bundle.bundle_id, label: bundle.label, config });
    }}>
      <div className="scratch-facts">
        <div><strong>Tiny · CPU</strong><span>{shape ? `${shape.n_layer} layer · ${shape.n_head} attention heads · ${shape.n_embd} coordinates` : "Scratch encoder"}</span>
          {shape && <span>Up to {shape.block_size} pieces per text · feed-forward width {shape.mlp_width}</span>}</div>
        <div><strong>{String(config.steps ?? "—")} updates</strong><span>Save the starting weights and every {String(config.checkpoint_interval ?? "configured")} updates.</span></div>
      </div>
      <details>
        <summary>Training settings</summary>
        <div className="context-help-row" style={{ gridTemplateColumns: "minmax(0, max-content) auto" }}>
          <p className="field__help">Training temperature changes how strongly score differences affect the loss for each question.</p>
          <ContextHelp term="encoder training settings">
            <p>The lab divides each allowed similarity score by the training temperature before giving the passages their shares. A lower temperature makes the highest scores take more of the total share. The loss falls as known answers receive more of that share.</p>
            <p>Questions per update sets the maximum number of training questions in a batch. The seed sets the starting weights and the order in which the lab picks questions.</p>
            <p>Context is the limit on pieces per question or passage. Coordinates are the numbers in its vector. The encoder compares the full lists of numbers when it ranks passages.</p>
            <Link to="/guides/embedding-training#6-turn-scores-into-a-penalty-then-change-the-weights">Follow the exact loss calculation</Link>
          </ContextHelp>
        </div>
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
          return <SettingRow key={field.name} field={field} inputId={inputId} helpId={`${inputId}-help`} problemId={`${inputId}-problem`} problem={problem}>
            {field.name === "checkpoint_location_id" ? <>
              <select {...control} value={locationId}>
                <option value="local">Lab data folder</option>
                {locationId !== "local" && !location && <option value={locationId} disabled>Selected location unavailable</option>}
                {locations.data?.locations.filter(item => item.id !== "local").map(item => <option key={item.id} value={item.id}
                  disabled={!item.connected}>{item.name}{item.connected ? "" : " (disconnected)"}</option>)}
              </select>
              {locations.isPending && <Loading label="Checking storage locations" />}
              {locations.isError && <ErrorState error={locations.error} retry={() => void locations.refetch()} />}
              <Link to="/storage">Manage storage locations</Link>
            </> : <input {...control} value={value} inputMode={field.type === "int" ? "numeric" : "decimal"} />}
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
        <button type="submit" className="button button--primary" disabled={!canStart}>
          {pending ? "Asking the queue…" : ahead ? "Add encoder to the queue" : "Start encoder training"}
        </button>
        {ahead && <p>Would be {ordinal(waiting.length + 1)} in the queue, after <Link to={`/runs/${ahead.id}`}>run {shortId(ahead)}</Link>.</p>}
      </div>

    </form>
  </>;
}

function TrainingPrediction({ bundleId }: { bundleId: string }) {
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
  return <section className="corpus-stack scratch-inset" aria-label="Make a prediction">
    <h3>Make a prediction</h3>
    <p>Which of the saved answers should score highly? Would the model learn the right lesson if an ungraded near match were treated as an unrelated passage?</p>
    {list.isPending && <Loading label="Finding a graded training question" />}
    {list.isError && <ErrorState error={list.error} retry={() => void list.refetch()} />}
    {list.isSuccess && !examples.length && <p>Open the saved questions to see the evidence available for this corpus.</p>}
    {!!examples.length && <label>Training question<select value={selected} onChange={event => setSelection(event.target.value)}>
      {examples.map(item => <option key={item.id} value={item.id}>{item.text}</option>)}
    </select></label>}
    {selected && query.isPending && <Loading label="Reading the saved grades" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {!!answers.length && <ul>
      {answers.map(item => <li key={item.id}><Link to={prepareEvidencePath(bundleId, { question: selected, passage: item.id })}>{passageTitle(item)}</Link></li>)}
    </ul>}
    {query.data && <details><summary>Check the saved reasoning</summary>
      <p>Each usable answer is a positive example. An ungraded passage has no recorded decision, so it cannot supply a negative example.</p>
      {negative && <p>The saved evidence marks <Link to={prepareEvidencePath(bundleId, { question: selected, passage: negative.id })}>{passageTitle(negative)}</Link> as usable unrelated text.</p>}
    </details>}
  </section>;
}
