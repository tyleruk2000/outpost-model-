import { useInfiniteQuery, useMutation, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import { runsQuery } from "../../api/queries";
import type { KindInfo } from "../../api/types";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { catalogueKey, corpusApi, volatileReads, type Summary } from "../embeddings/api";
import { MiniLMSetup } from "../embeddings/MiniLMSetup";
import { MiniLMPreparation } from "../embeddings/MiniLMPreparation";
import { miniLMApi, miniLMSetupQuery } from "../embeddings/minilmApi";
import { locationsQuery } from "../storage/locations";
import { ControlHelp, useExplained } from "../../components/ControlHelp";
import type { EncoderAdmission } from "./EncoderAdmission";
import { ordinal, queuePlace } from "./queue";
import { trainControlId } from "../../content/controls";
import { SettingRow } from "./SettingRow";

export function MiniLMTrainForm({ kind, bundleId, selectBundle, admission }: {
  kind: KindInfo; bundleId: string; selectBundle: (id: string) => void; admission: EncoderAdmission;
}) {
  const bundleHelp = useId();
  const catalogue = useInfiniteQuery({ ...volatileReads, queryKey: catalogueKey,
    queryFn: ({ pageParam, signal }) => corpusApi.list(pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: page => page.next_after });
  const bundles = catalogue.data?.pages.flatMap(page => page.items) ?? [];
  const saved = useQuery({ ...volatileReads, queryKey: ["embedding-bundle", bundleId],
    queryFn: ({ signal }) => corpusApi.detail(bundleId, signal), enabled: Boolean(bundleId) });
  const bundle = saved.data ?? bundles.find(item => item.bundle_id === bundleId);
  return <section className="corpus corpus-stack" aria-labelledby="minilm-train-heading">
    <h2 id="minilm-train-heading" className="corpus-heading">Adapt a pretrained embedding model</h2>
    <p>MiniLM is an embedding model that maps questions and passages to lists of numbers for search. It starts with pretrained weights and its matching WordPiece tokeniser. This run adapts it on the CPU using your labelled questions and passages, then checks ranking on held-back questions.</p>
    <MiniLMSetup />
    <div className="corpus-fields">
      <label>Saved pair bundle
        <select value={bundleId} aria-describedby={bundleHelp} data-explain="train.minilm.pair_bundle_id" onChange={event => selectBundle(event.target.value)}>
          <option value="">Choose a prepared corpus</option>
          {bundleId && !bundles.some(item => item.bundle_id === bundleId) && <option value={bundleId}>{bundle?.label ?? bundleId}</option>}
          {bundles.map(item => <option value={item.bundle_id} key={item.bundle_id}>{item.label}{item.private ? " · Private" : ""}</option>)}
        </select>
      </label>
    </div>
    <ControlHelp id="train.minilm.pair_bundle_id" describedId={bundleHelp} />
    {catalogue.isPending && <Loading label="Loading prepared corpora" />}
    {catalogue.isError && <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />}
    {catalogue.hasNextPage && <button className="button" type="button" data-no-explain="paging" disabled={catalogue.isFetchingNextPage}
      onClick={() => void catalogue.fetchNextPage()}>Load more corpora</button>}
    {!bundleId && <Empty title="Choose a saved pair bundle" hint="Prepare passages, questions and grades for this run."
      action={<Link to="/embeddings">Open Embeddings Prepare</Link>} />}
    {Boolean(bundleId) && !bundle && saved.isPending && <Loading label="Opening the selected corpus" />}
    {saved.isError && <ErrorState error={saved.error} retry={() => void saved.refetch()} />}
    {bundle && !saved.isError && <TrainDraft key={bundle.bundle_id} kind={kind} bundle={bundle} admission={admission} />}
  </section>;
}

const fixed = new Set(["base_id", "pair_bundle_id", "device", "checkpoint_location_id"]);

function TrainDraft({ kind, bundle, admission }: { kind: KindInfo; bundle: Summary; admission: EncoderAdmission }) {
  const prefix = useId();
  const fields = kind.settings.fields.filter(field => !fixed.has(field.name));
  const defaults = Object.fromEntries(fields.map(field => [field.name, String(field.default ?? "")]));
  const [values, setValues] = useState(defaults);
  const [place, setPlace] = useState("local");
  const [confirmed, setConfirmed] = useState(false);
  const setup = useQuery(miniLMSetupQuery);
  const runs = useQuery(runsQuery);
  const locations = useQuery(locationsQuery);
  const prepared = useMutation({ mutationFn: miniLMApi.prepare, retry: false });
  const parsed = Object.fromEntries(fields.map(field => [field.name, Number(values[field.name])]));
  const valid = fields.every(field => {
    const current = Number(values[field.name]);
    const max = Math.min(field.max ?? Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER);
    return values[field.name] !== "" && Number.isFinite(current) && current >= (field.min ?? 0) && current <= max
      && (field.type !== "integer" || Number.isSafeInteger(current));
  });
  const config = {
    ...parsed, pair_bundle_id: bundle.bundle_id, device: "cpu", checkpoint_location_id: place, confirm_private: confirmed,
  };
  const connected = place === "local" || locations.data?.locations.some(item => item.id === place && item.connected);
  const canPrepare = valid && connected && setup.data?.runtime_present && setup.data.asset_directory_present
    && (!bundle.private || confirmed) && !prepared.isPending && !admission.pending;
  const canTrain = Boolean(canPrepare && prepared.data?.counts.retained_training_queries && !admission.blocked);
  const queue = queuePlace(runs.data);
  const checkHelp = useExplained("train.encoder.minilm_check_input", "action");
  const startHelp = useExplained("train.encoder.minilm_start", "action");
  const update = (name: string, value: string) => {
    prepared.reset();
    setValues(current => ({ ...current, [name]: value }));
  };
  return <form className="corpus-panel corpus-stack" onSubmit={event => {
    event.preventDefault();
    if (canTrain) void admission.start({ kind: "minilm", id: bundle.bundle_id, label: bundle.label, config });
  }}>
    <h3 className="corpus-heading">Training settings</h3>
    <p>6 layers · 12 heads · 384 coordinates. A question or passage needs to fit within 254 content pieces plus two markers to be kept for training.</p>
    <p>Start with the shown settings to check how the existing model adapts. Step zero saves the starting weights for comparison.</p>
    {fields.map(field => {
      const inputId = `${prefix}-${field.name}`;
      // The form already admits only numbers that JavaScript can safely represent.
      const max = Math.min(field.max ?? Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER);
      return <SettingRow key={field.name} kind="minilm" field={{ ...field, max }} inputId={inputId} helpId={`${inputId}-help`} problemId={`${inputId}-problem`}>
        <input className="field__input field__input--mono field__input--short" id={inputId} type="number"
          aria-describedby={`${inputId}-help`} data-explain={trainControlId("minilm", field.name)} value={values[field.name]} min={field.min ?? undefined} max={field.max ?? undefined}
          step={field.type === "integer" ? 1 : "any"} onChange={event => update(field.name, event.target.value)} />
      </SettingRow>;
    })}
    <div className="setting">
      <div className="setting__control">
        <label className="field__label" htmlFor={`${prefix}-location`}>Checkpoint location</label>
        <select className="field__input" id={`${prefix}-location`} value={place} aria-describedby={`${prefix}-location-help`} data-explain="train.minilm.checkpoint_location_id"
          onChange={event => { prepared.reset(); setPlace(event.target.value); }}>
          <option value="local">Lab data folder</option>
          {locations.data?.locations.filter(item => item.id !== "local")
            .map(item => <option key={item.id} value={item.id}>{item.name}{item.connected ? "" : " · Offline"}</option>)}
        </select>
      </div>
      <div className="setting__about">
        <ControlHelp id="train.minilm.checkpoint_location_id" describedId={`${prefix}-location-help`} />
      </div>
    </div>
    {locations.isError && <ErrorState error={locations.error} retry={() => void locations.refetch()} />}
    {!connected && <p role="status">Reconnect the checkpoint location or choose the lab data folder.</p>}
    {!valid && <p role="status">Enter training settings within their shown limits.</p>}
    {bundle.private && <div className="setting">
      <label className="choice"><input type="checkbox" checked={confirmed} aria-describedby={`${prefix}-private-help`} data-explain="train.minilm_form.confirm_private" onChange={event => {
        prepared.reset();
        setConfirmed(event.target.checked);
      }} />Confirm local use of this private pair bundle</label>
      <div className="setting__about">
        <ControlHelp id="train.minilm_form.confirm_private" describedId={`${prefix}-private-help`} />
      </div>
    </div>}
    <p className="field__help">Check training input to see which prepared examples fit MiniLM. Start uses the eligible examples and saves the run in Runs.</p>
    <div className="corpus-actions">
      <button type="button" className="button" disabled={!canPrepare} data-action="train.encoder.minilm_check_input"
        aria-describedby={checkHelp.help.describedId} onClick={() => prepared.mutate(config)}>Check training input</button>
      <button type="submit" className="button button--primary" disabled={!canTrain} data-action="train.encoder.minilm_start"
        aria-describedby={startHelp.help.describedId}>{queue.ahead ? "Queue MiniLM run" : "Start MiniLM run"}</button>
    </div>
    <ControlHelp {...checkHelp.help} />
    <ControlHelp {...startHelp.help} />
    {queue.ahead ? <p>This run would be {ordinal(queue.waiting.length + 1)} in the queue.</p> : null}
    {prepared.isPending && <Loading label="Checking which pairs MiniLM can train on" />}
    {prepared.isError && <ErrorState error={prepared.error} />}
    {prepared.data && <MiniLMPreparation prepared={prepared.data} />}
  </form>;
}
