import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "react-router";
import { api } from "../../api/client";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { ContextHelp } from "../../components/ContextHelp";
import { Explained } from "../../components/ControlHelp";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { typeLabel } from "../../api/tokeniserQueries";
import { FitModel } from "./FitModel";
import { Fingerprints, HeldBackScores } from "./HeldBackScores";
import { InspectCounts } from "./InspectCounts";
import { modelPath, modelQuery, serviceError, type Limits, type ModelEntry } from "./api";
import "./ngram.css";
import { formatCount } from "../../components/format";
import { shortId } from "../../components/recordNames";
import { focusIsLost } from "../../components/focusKeeper";

/** A short duration, readable: milliseconds below one second (0.0036 s reads 3.6 ms). */
export function seconds(value: number): string {
  return value < 1 ? `${Number((value * 1000).toPrecision(2))} ms` : `${value.toFixed(2)} s`;
}

function SavedModel({ entry, limits, onDeleted }: { entry: ModelEntry; limits: Limits; onDeleted: () => void }) {
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<{ error: unknown; action: "export" }>();
  const [notice, setNotice] = useState("");
  const download = useRef<HTMLButtonElement>(null);
  const work = useRef<AbortController | null>(null);
  useEffect(() => () => work.current?.abort(), []);
  // After a retried export succeeds, the export button takes focus once the error and its
  // retry button have left the screen, not on the next frame: on a slow machine that frame
  // could come before the redraw, find focus still on the retry button and leave it there,
  // to be lost when the button was removed.
  const focusAfterRetry = useRef(false);
  useEffect(() => {
    if (!focusAfterRetry.current || failure) return;
    focusAfterRetry.current = false;
    if (focusIsLost()) download.current?.focus();
  });
  // The shared preview and confirmation (server: the `ngram-model` kind in deletion_kinds.py).
  const deletion = serverDeletion("ngram-model", entry.id);

  async function act(action: "export") {
    if (busy) return;
    const controller = new AbortController();
    work.current = controller;
    setBusy(true);
    setFailure(previous => previous?.action === action ? previous : undefined);
    setNotice("");
    try {
      const blob = await api.getBlob(modelPath(entry.id) + "/export", { signal: controller.signal });
      if (controller.signal.aborted) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url; link.download = `ngram-${entry.id}.json`;
      document.body.append(link);
      try { link.click(); } finally { link.remove(); window.setTimeout(() => URL.revokeObjectURL(url), 1000); }
      const retryHadFocus = document.activeElement?.closest('[role="alert"]') != null;
      focusAfterRetry.current = retryHadFocus;
      setFailure(undefined);
      setNotice("Model export is ready.");
    } catch (error) {
      if (!controller.signal.aborted) setFailure({ error, action });
    } finally { if (!controller.signal.aborted) setBusy(false); }
  }
  return <>
    {"error" in entry ? <ErrorState error={serviceError(entry.error)} /> : <>
      <h3>{entry.dataset_name} · {entry.order === 2 ? "bigram" : "trigram"}</h3>
      <dl className="ngram-facts">{[
        ["Training tokens", formatCount(entry.training_tokens)], ["Observed histories", formatCount(entry.contexts)],
        ["Distinct history–next-token pairs", formatCount(entry.pairs)], ["Counting time", seconds(entry.fit_seconds)],
        ["Saved size", formatCount(entry.saved_bytes) + " bytes"], ["Smoothing amount", entry.alpha],
      ].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
      <p>{entry.order === 3 ? "Histories and distinct pairs include both one-token and two-token rows." : "Each row describes what followed one preceding token."} Repeated observations of the same next token increase its count within that row.</p>
      <p>Source <Link to={'/datasets/' + entry.dataset_id}>{entry.dataset_name}</Link>{entry.dataset_private ? " (private)" : ""} · frozen {typeLabel(entry.tokeniser_type).toLowerCase()} tokeniser <Link to={'/tokenisers/' + entry.tokeniser_id}>{entry.tokeniser_id}</Link> · {entry.vocab_size} vocabulary entries · token storage {entry.token_location_id}.</p>
      <p>These figures come from the saved header. Looking up counts, continuing text, scoring and exporting check the complete saved table. Lookups and draws use the stored tokeniser even if the source is gone. To score again, reconnect the original text, tokeniser and prepared token storage.</p>
      <Fingerprints evidence={entry.input_evidence} />
    </>}
    <div className="ngram-actions">
      {!("error" in entry) && <Explained action="ngram.saved.export">{control => <button {...control} ref={download} className="button" disabled={busy} onClick={() => void act("export")}>Export model</button>}</Explained>}
    </div>
    <ConfirmDeletion key={entry.id} title="Delete this saved model?" load={deletion.load} confirm={deletion.confirm} unavailable={busy ? "Wait for the export to finish." : null}
      describe={() => <p>The saved count table <code>{entry.id}</code> goes from the lab. The dataset, the tokeniser and the encoded token files stay.</p>}
      opener={(open, disabled) => <Explained action="ngram.saved.delete">{control => <button {...control} type="button" className="button" disabled={disabled}
        onClick={() => { setFailure(undefined); open(); }}>Delete model</button>}</Explained>}
      deleteButton={(remove, disabled, pending) => <Explained action="ngram.saved.confirm_delete">{control => <button {...control} type="button" className="button"
        disabled={disabled} onClick={remove}>{pending ? "Deleting…" : "Confirm deletion"}</button>}</Explained>}
      onDeleted={() => onDeleted()} />
    {!("error" in entry) && <div className="context-help-row">
      <p>The exported JSON keeps the table and tokeniser so you can repeat a lookup or draw in the terminal. The lab cannot read an exported file back in; to use a model here again, keep its saved copy or fit it again.</p>
      <ContextHelp term="using the exported model">
        <p>Use the absolute path to your downloaded model, the exact prompt and candidate IDs shown on this page, and the same seed, temperature and candidate limit (top-k). For the same number of draws, pass <strong>New tokens</strong> as <code>--draws</code>.</p>
        <p>To repeat a held-back score, also give the absolute path to the original lab data folder. The command checks the original text, tokeniser and both encoded splits against the recorded fingerprints. It then computes the score using target IDs from the verified validation split.</p>
        <Link to="/guides/concepts-ngram-baseline#reproduce-outside-the-app">Open the exported table in the terminal</Link>
      </ContextHelp>
    </div>}
    <div role="status">{busy ? "Working on the saved model…" : notice}</div>
    {failure && <ErrorState error={failure.error} retry={() => void act(failure.action)} />}
    {!("error" in entry) && <><InspectCounts model={entry} limits={limits} /><HeldBackScores model={entry} /></>}
  </>;
}

export function NgramLab() {
  const { modelId } = useParams();
  const navigate = useNavigate();
  const catalogue = useQuery(modelQuery);
  const picker = useRef<HTMLSelectElement>(null);
  const mounted = useRef(false);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const selectionEpoch = useRef(0);
  const previous = useRef(modelId);
  if (previous.current !== modelId) { selectionEpoch.current++; previous.current = modelId; }
  const epoch = selectionEpoch.current;
  const data = catalogue.data;
  const selected = data?.models.find(m => m.id === modelId);
  const [notice, setNotice] = useState("");
  const select = (id: string) => { setNotice(""); void navigate(id ? "/ngram/" + encodeURIComponent(id) : "/ngram"); };
  // After a deletion the choice takes focus once the deleted model has left the screen, not on
  // the next frame: the deletion question focuses its own closing line when it redraws, and is
  // then removed with the model, which on a slow machine left focus on nothing.
  const focusAfterRemoval = useRef(false);
  useEffect(() => {
    if (!focusAfterRemoval.current || modelId) return;
    focusAfterRemoval.current = false;
    picker.current?.focus();
  });
  // After a fit the choice takes focus once the new model is open, for the same reason: the
  // fitting form that had focus moves below the open model, and is drawn again there.
  const focusAfterFit = useRef<string>(undefined);
  useEffect(() => {
    if (!focusAfterFit.current || focusAfterFit.current !== modelId) return;
    focusAfterFit.current = undefined;
    picker.current?.focus();
  });
  const removed = () => {
    focusAfterRemoval.current = true;
    select(""); setNotice("Saved model deleted."); void catalogue.refetch();
  };
  const saved = async (id: string) => {
    await catalogue.refetch();
    if (!mounted.current || epoch !== selectionEpoch.current) return;
    focusAfterFit.current = id;
    select(id);
  };
  const open = !!selected && !("error" in selected);
  const fit = data && <FitModel limits={data.limits} onSaved={saved} />;
  return <Page title="N-gram lab" lede={<>Build a language model by counting. See which token followed a short piece of text, then test those counts on writing the model never practised on.
    It counts a <Link to="/datasets">dataset</Link> cut by a <Link to="/tokenisers">tokeniser</Link>; its held-back score is a baseline for a <Link to="/train">GPT you train</Link>.</>}>
    <div className="ngram">
      {catalogue.isError && <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />}
      {catalogue.isPending && <Loading label="Loading saved count models" />}
      {data && <>
        <nav aria-label="Lesson sections" className="ngram-actions">
          {!open && <a href="#fit-heading">Fit a model</a>}<a href="#saved-heading">Saved models</a>
          {open && <><a href="#counts-heading">Look up counts</a>
            <a href="#continue-heading">Draw tokens</a><a href="#scores-heading">Test predictions</a>
            <a href="#fit-heading">Fit a model</a></>}
        </nav>
        {/* An open model comes first, so its counts are in the first view; fitting another one follows it. */}
        {!open && fit}
        <section className="ngram-section" aria-labelledby="saved-heading"><h2 id="saved-heading">Saved count models</h2>
          <Explained id="ngram.saved.model">{control => <label>Saved model<select {...control} ref={picker} value={modelId ?? ""} onChange={e => select(e.target.value)}>
            <option value="">Choose a model</option>
            {modelId && !selected && <option value={modelId}>Missing model · {shortId(modelId, "countModel")}</option>}
            {data.models.map(entry => <option key={entry.id} value={entry.id}>{"error" in entry ? "Unavailable" : entry.dataset_name + " · " + (entry.order === 2 ? "bigram" : "trigram")} · {shortId(entry.id, "countModel")}</option>)}
          </select></label>}</Explained>
          <button className="button" data-no-explain="view" onClick={() => void catalogue.refetch()}>Reload saved models</button>
          <div role="status">{notice || (catalogue.isFetching ? "Reading saved headers…" : "")}</div>
          {!data.models.length && <Empty title="No saved count models" hint="Choose a dataset and a ready tokeniser above, then fit your first table." />}
          {modelId && !selected && <p role="alert">This model is missing from the saved collection. Reload the list, choose another model or fit a new one.</p>}
          {selected && <SavedModel key={selected.id} entry={selected} limits={data.limits} onDeleted={removed} />}
        </section>
        {open && fit}
      </>}
    </div>
  </Page>;
}
