/**
 * The Train screen's guided experiments (`/train/experiments`): every entry of the
 * server's catalogue (`training/experiments.py`), each with its question, what to look
 * for, why, and, kept apart from those, what happened when it was run for real
 * (`measured`: three seeds on the built-in sample); then "Run both", which creates the
 * baseline and variant runs, queued in order, and opens the experiment's page.
 */

import { ControlHelp, useExplained } from "../../components/ControlHelp";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { LearningFlow } from "../../components/LearningFlow";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link, useNavigate } from "react-router";
import { runsQuery } from "../../api/queries";
import type { CatalogueEntry, DatasetInfo, ExperimentRecord, KindInfo, Measured, MeasuredCheck, NewExperiment, RunConfig, SettingField, TokeniserInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { ReadyDatasetOption, UnavailableDatasets } from "../../components/DatasetPickerOptions";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { locationsQuery } from "../../api/locationQueries";
import { typeLabel } from "../../api/tokeniserQueries";
import { switchIsOn } from "./form";
import { catalogueQuery, experimentPath, startExperiment } from "../../api/trainQueries";
import { queuePlace, shortId } from "./queue";

/** What each measured number is, as `scripts/calibrate_experiments.py` and `docs/experiments.md` define it. */
const MEASURES: Record<string, string> = {
  val_loss: "final validation loss",
  train_loss: "final training loss",
  first_val_loss: "validation loss at the first evaluation (step 50)",
  best_val_loss: "lowest validation loss",
  val_rise_from_best: "rise of the validation loss from its lowest",
  val_loss_per_char: "final validation loss per character",
  best_val_loss_per_char: "lowest validation loss per character",
  val_loss_last_position: "validation loss at the last place of each window",
  val_loss_other_positions: "validation loss at every other place",
  word_share: "share of sample words that are real words",
  largest_rise: "largest one-step jump in the loss",
  early_rise: "largest one-step jump in the first 100 steps",
  share_over_1: "share of steps whose gradient was over 1.0",
  first_block_grad_first_eval: "first block's gradient at the first evaluation",
  last_block_grad_first_eval: "last block's gradient at the first evaluation",
  seconds: "seconds the run took",
};

/** Shares are measured as fractions and read as percentages. */
const SHARES = new Set(["word_share", "share_over_1"]);

/** Gradient norms span several orders of magnitude, so they keep significant figures rather than decimals. */
const GRADIENTS = new Set(["first_block_grad_first_eval", "last_block_grad_first_eval"]);

const plain = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 5 });
const losses = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const significant = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3 });
const tenths = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

export function measureName(metric: string): string {
  return MEASURES[metric] ?? metric.replace(/_/g, " ");
}

export function capitalised(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/**
 * A measured number, each kind to one precision: shares as whole percentages, seconds
 * to a tenth, gradient norms to three significant figures, and losses (in nats per
 * token, or per character where the measure says so) to three decimals. A gradient
 * stored as 0 was below 0.000005: the catalogue keeps five decimals.
 */
export function formatMeasure(metric: string, value: number): string {
  if (SHARES.has(metric)) return `${Math.round(value * 100)}%`;
  if (metric === "seconds") return tenths.format(value);
  if (GRADIENTS.has(metric)) return value === 0 ? "<0.00001" : significant.format(value);
  return losses.format(value);
}

/** A difference in a measure: percentage points for a share. */
function formatDifference(metric: string, value: number): string {
  return SHARES.has(metric) ? `${Math.round(value * 100)} percentage points` : plain.format(value);
}

/** One measured check in words: what held between the two runs in every seed. */
export function describeCheck({ metric, op, value }: MeasuredCheck): string {
  const name = measureName(metric);
  switch (op) {
    case "ratio_above":
      return `the variant's ${name} was more than ${plain.format(value)} times the baseline's`;
    case "ratio_below":
      return `the variant's ${name} was less than ${plain.format(value)} times the baseline's`;
    case "diff_above":
      return value >= 0
        ? `the variant's ${name} was more than ${formatDifference(metric, value)} above the baseline's`
        : `the variant's ${name} was no more than ${formatDifference(metric, -value)} below the baseline's`;
    case "diff_below":
      return value <= 0
        ? `the variant's ${name} was more than ${formatDifference(metric, -value)} below the baseline's`
        : `the variant's ${name} was less than ${formatDifference(metric, value)} above the baseline's`;
    case "variant_above":
      return `the variant's ${name} was above ${formatMeasure(metric, value)}`;
    case "baseline_above":
      return `the baseline's ${name} was above ${formatMeasure(metric, value)}`;
    case "close":
      return `the two runs' ${name} was within ${formatDifference(metric, value)} of each other`;
    default:
      return `${name}: ${op} ${value}`;
  }
}

/** A run's changes to the Tiny preset in words, with the form's own labels: "No position embeddings", "Layers 6". */
function describeChanges(changes: RunConfig, fields: SettingField[]): string {
  const parts = Object.entries(changes).map(([name, value]) => {
    const field = fields.find((item) => item.name === name);
    if (!field) return `${name} ${String(value)}`;
    if (field.type === "switch") return switchIsOn(field, String(value)) ? field.label : `${field.label} off`;
    return `${field.label} ${String(value)}`;
  });
  return parts.length > 0 ? `${parts.join(", ")}.` : "the Tiny preset as it is.";
}

export function spread(metric: string, [mean, lowest, highest]: [number, number, number]): string {
  return `${formatMeasure(metric, mean)} (${formatMeasure(metric, lowest)} to ${formatMeasure(metric, highest)})`;
}

function MeasuredResult({ measured, titleId }: { measured: Measured; titleId: string }) {
  const checks = measured.check === null ? [] : Array.isArray(measured.check) ? measured.check : [measured.check];
  return (
    <section className="experiment__measured" aria-labelledby={titleId}>
      <h3 className="experiment__label" id={titleId}>
        What happened when this was run
      </h3>
      <div className="table-scroll">
        <table className="data-table experiment__numbers">
          <caption className="experiment__caption">
            Mean over three seeds, with the lowest and highest in brackets. Losses are in nats per token, or per character where the measure says
            so; gradients are the size (norm) of a block's gradient.
          </caption>
          <thead>
            <tr>
              <th scope="col">Measure</th>
              <th scope="col" className="data-table__num">
                Baseline
              </th>
              <th scope="col" className="data-table__num">
                Variant
              </th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(measured.numbers).map(([metric, pair]) => (
              <tr key={metric}>
                <th scope="row">{capitalised(measureName(metric))}</th>
                <td className="data-table__num">{spread(metric, pair.baseline)}</td>
                <td className="data-table__num">{spread(metric, pair.variant)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {checks.length > 0 ? <p>Held in all three seeds: {checks.map(describeCheck).join("; and ")}.</p> : null}
      <p className="experiment__meta">Measured on: {measured.settings}</p>
    </section>
  );
}

interface TokeniserPickProps {
  /** Which run's tokeniser this picks, and so which explanation it shows. */
  role: "baseline" | "variant";
  label: string;
  choices: TokeniserInfo[];
  value: string | undefined;
  onChange: (id: string) => void;
  /** What is needed, said when there is no choice. */
  missing: string;
  make: { to: string; text: string } | null;
}

/** A picker for one run's tokeniser, or, with none of its kind ready, what to make. */
function TokeniserPick({ role, label, choices, value, onChange, missing, make }: TokeniserPickProps) {
  const help = useExplained(role === "baseline" ? "train.experiments.baseline_tokeniser" : "train.experiments.variant_tokeniser");
  if (choices.length === 0) {
    return (
      <p className="experiment__meta">
        {missing} {make ? <Link to={make.to}>{make.text}</Link> : null}
      </p>
    );
  }
  const options = choices.map((item) => (
    <option key={item.id} value={item.id}>
      {typeLabel(item.type)}, {formatCount(item.vocab_size)} tokens ({item.id})
    </option>
  ));
  return (
    <div className="explained">
      <label className="experiment__variant">
        <span className="field__label">{label}</span>
        {role === "baseline"
          ? <select className="field__input" value={value} data-explain="train.experiments.baseline_tokeniser"
              aria-describedby={help.help.describedId} onChange={(event) => onChange(event.target.value)}>{options}</select>
          : <select className="field__input" value={value} data-explain="train.experiments.variant_tokeniser"
              aria-describedby={help.help.describedId} onChange={(event) => onChange(event.target.value)}>{options}</select>}
      </label>
      <ControlHelp {...help.help} />
    </div>
  );
}

interface EntryProps {
  entry: CatalogueEntry;
  fields: SettingField[];
  /** The shared dataset and default tokeniser, when ready. */
  datasetId: string | undefined;
  tokeniserId: string | undefined;
  /** The ready tokenisers of the dataset, for the variant of an experiment that compares two. */
  tokenisers: TokeniserInfo[];
  busy: boolean;
  pending: boolean;
  refusal: unknown;
  onRun: (body: NewExperiment) => void;
  /** The id of the one "Run both" explanation, drawn once above the list. */
  runHelpId: string;
}

function ExperimentEntry({ entry, fields, datasetId, tokeniserId, tokenisers, busy, pending, refusal, onRun, runHelpId }: EntryProps) {
  const id = useId();
  const needsVariant = entry.needs.includes("variant_tokeniser");
  const needsLocation = entry.needs.includes("variant_location");
  const locations = useQuery({ ...locationsQuery, enabled: needsLocation });
  const [chosenLocation, setLocation] = useState("");
  const external = locations.data?.locations.filter((item) => item.id !== "local") ?? [];
  const second = external.find((item) => item.id === chosenLocation && item.connected) ?? external.find((item) => item.connected);
  // An experiment that compares two tokenisers was measured with characters for the
  // baseline and byte pairs for the variant, so each picker offers only its own kind,
  // whatever the shared picker holds.
  const characters = tokenisers.filter((item) => item.type === "char");
  const bytePairs = tokenisers.filter((item) => item.type === "bpe");
  const [chosenBaseline, setChosenBaseline] = useState<string | undefined>(undefined);
  const [chosenVariant, setChosenVariant] = useState<string | undefined>(undefined);
  const baselineId = needsVariant
    ? (characters.find((item) => item.id === chosenBaseline) ?? characters.find((item) => item.id === tokeniserId) ?? characters[0])?.id
    : tokeniserId;
  const variantId = (bytePairs.find((item) => item.id === chosenVariant) ?? bytePairs[0])?.id;
  const ready = datasetId !== undefined && baselineId !== undefined && (!needsVariant || variantId !== undefined) && (!needsLocation || !!second);

  const run = () => {
    if (!ready || datasetId === undefined || baselineId === undefined) return;
    const body: NewExperiment = { catalogue_id: entry.id, dataset_id: datasetId, tokeniser_id: baselineId };
    if (needsLocation && second) body.variant_location_id = second.id;
    if (needsVariant) body.variant_tokeniser_id = variantId ?? null;
    onRun(body);
  };
  const makeLink = datasetId ? `/tokenisers?dataset=${encodeURIComponent(datasetId)}` : null;
  const locationHelp = useExplained("train.experiments.second_location");

  return (
    <li className="experiment" aria-labelledby={`${id}-title`}>
      <div className="experiment__head">
        <h2 className="experiment__title" id={`${id}-title`}>
          {entry.title}
        </h2>
        <p className="experiment__question">{entry.question}</p>
        {entry.measured && <p className="experiment__answer">
          <span className="experiment__answer-label">When it was run: </span>{entry.measured.summary}
        </p>}
      </div>
      <div className="experiment__actions">
        {needsVariant ? (
          <>
            <TokeniserPick
              role="baseline"
              label="The baseline's tokeniser (characters)"
              choices={characters}
              value={baselineId}
              onChange={setChosenBaseline}
              missing="This experiment's baseline trains with a character tokeniser of the same dataset."
              make={makeLink ? { to: makeLink, text: "Make a character tokeniser" } : null}
            />
            <TokeniserPick
              role="variant"
              label="The variant's tokeniser (byte pairs)"
              choices={bytePairs}
              value={variantId}
              onChange={setChosenVariant}
              missing="This experiment's variant trains with a byte-pair tokeniser of the same dataset, to compare with characters."
              make={makeLink ? { to: makeLink, text: "Make a byte-pair tokeniser" } : null}
            />
          </>
        ) : null}
        {needsLocation && (locations.isPending ? <Loading label="Loading storage locations" /> :
          locations.isError ? <ErrorState error={locations.error} retry={() => void locations.refetch()} /> :
          <>
            <label className="experiment__variant"><span className="field__label">Second token location</span>
              <select className="field__input" value={second?.id ?? ""} data-explain="train.experiments.second_location"
                aria-describedby={locationHelp.help.describedId} onChange={(event) => setLocation(event.target.value)}>
                {!second && <option value="">Choose a connected folder</option>}
                {external.map(item => <option key={item.id} value={item.id} disabled={!item.connected}>{item.name}{item.connected ? "" : " (disconnected)"}</option>)}
              </select>
            </label>
            <ControlHelp {...locationHelp.help} />
            <p className="field__help">Choose a connected folder to compare reading the same tokens from that drive and from the lab data folder.</p>
            {!second && <p>Reconnect a registered folder or <Link to="/storage">add a location on Storage</Link> to run the pair.</p>}
          </>)}
        <button type="button" className="button button--primary" disabled={!ready || busy} data-action="train.experiments.run_both"
          aria-describedby={runHelpId} onClick={run}>
          {pending ? "Starting…" : "Run both"}
        </button>
      </div>
      {refusal ? <ErrorState error={refusal} /> : null}
      <details className="experiment__details">
        <summary>Compare settings and results</summary>
        <div className="experiment__body">
          <div className="experiment__look">
            <p className="experiment__meta">
              {needsLocation ? "Both runs use the same model, text, seed and checkpoint folder. Only the location of their token files changes."
                : <>Baseline: {describeChanges(entry.base, fields)} Variant: {describeChanges(entry.variant, fields)}</>}
            </p>
            <h3 className="experiment__label">What to look for</h3>
            <p>{entry.look_for}</p>
            <details className="experiment__why">
              <summary>Why it happens</summary>
              <p>{entry.why}</p>
            </details>
            <p className="experiment__meta">Where to compare them: {entry.where}</p>
          </div>
          {entry.measured ? (
            <MeasuredResult measured={entry.measured} titleId={`${id}-measured`} />
          ) : (
            <p className="experiment__meta">{needsLocation ? "Run the pair to measure these two locations on this machine." : "This experiment has not been measured yet."}</p>
          )}
        </div>
      </details>
    </li>
  );
}

export interface ExperimentsProps {
  kind: KindInfo;
  /** The datasets that are ready to train on. */
  datasets: DatasetInfo[];
  /** The datasets that are not ready. */
  notReady: DatasetInfo[];
  tokenisers: TokeniserInfo[];
}

export function Experiments({ kind, datasets, notReady, tokenisers }: ExperimentsProps) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const catalogue = useQuery(catalogueQuery);
  const runs = useQuery(runsQuery);
  const pickerId = useId();
  const datasetHelp = useExplained("train.experiments.dataset");
  const tokeniserHelp = useExplained("train.experiments.tokeniser");
  // Every experiment's "Run both" does the same thing, so it is explained once, above the list.
  const runHelp = useExplained("train.experiments.run_both", "action");
  const [chosenDataset, setChosenDataset] = useState<string | undefined>(undefined);
  const [chosenTokeniser, setChosenTokeniser] = useState<string | undefined>(undefined);

  const start = useMutation({
    mutationFn: startExperiment,
    onSuccess: (record: ExperimentRecord) => {
      for (const run of record.runs ?? []) client.setQueryData(["runs", run.id], run);
      void client.invalidateQueries({ queryKey: ["runs"] });
      navigate(experimentPath(record.id));
      document.documentElement.scrollTop = 0;
    },
  });

  const dataset = datasets.find((item) => item.id === chosenDataset) ?? datasets[0];
  const ready = tokenisers.filter((item) => item.dataset_id === dataset?.id && item.status === "ready");
  // Prefer the reference tokeniser when one is ready.
  const tokeniser = ready.find((item) => item.id === chosenTokeniser) ?? ready.find((item) => item.type === "char") ?? ready[0];
  const { ahead } = queuePlace(runs.data);

  let list;
  if (catalogue.isPending) list = <Loading label="Loading the experiments" />;
  else if (catalogue.isError) list = <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />;
  else if (catalogue.data.length === 0) list = <Empty title="No guided experiments" hint="The server lists none; its log in the terminal says why." />;
  else {
    list = (<>
      <div className="experiments__run-help">
        <p className="experiments__run-help-title">What each <strong>Run both</strong> button does</p>
        <ControlHelp {...runHelp.help} />
      </div>
      <ol className="experiments__list" aria-label="Guided experiments">
        {catalogue.data.map((entry) => (
          <ExperimentEntry
            key={entry.id}
            entry={entry}
            fields={kind.settings.fields}
            datasetId={dataset?.id}
            tokeniserId={tokeniser?.id}
            tokenisers={ready}
            busy={start.isPending}
            pending={start.isPending && start.variables?.catalogue_id === entry.id}
            refusal={start.isError && start.variables?.catalogue_id === entry.id ? start.error : null}
            onRun={(body) => start.mutate(body)}
            runHelpId={runHelp.help.describedId}
          />
        ))}
      </ol>
    </>);
  }

  return (
    <div className="experiments">
      <div className="experiments__pickers">
        <LearningFlow label="How to compare two runs" steps={[
          { visual: "adjust", label: "Baseline", detail: "Train the starting setup first.", why: "Its results give you a reference for the second run." },
          { visual: "repeat", label: "Variant", detail: "Use the same text with one change.", why: "Holding the examples steady helps isolate the effect of that change." },
          { visual: "compare", label: "Compare", detail: "See what changed in the results.", why: "The measured difference helps you answer the experiment’s question." },
        ]} />
        <div className="experiments__fields">
          <label className="experiments__field" htmlFor={`${pickerId}-dataset`}>
            <span className="field__label">Dataset</span>
            <select
              id={`${pickerId}-dataset`}
              className="field__input"
              value={dataset?.id}
              data-explain="train.experiments.dataset"
              aria-describedby={`${datasetHelp.help.describedId} ${pickerId}-dataset-help`}
              onChange={(event) => {
                setChosenDataset(event.target.value);
                setChosenTokeniser(undefined);
              }}
            >
              {datasets.map((item) => (
                <ReadyDatasetOption key={item.id} item={item} />
              ))}
            </select>
          </label>
          {ready.length > 0 ? (
            <label className="experiments__field" htmlFor={`${pickerId}-tokeniser`}>
              <span className="field__label">Tokeniser</span>
              <select id={`${pickerId}-tokeniser`} className="field__input" value={tokeniser?.id} data-explain="train.experiments.tokeniser"
                aria-describedby={`${tokeniserHelp.help.describedId} ${pickerId}-tokeniser-help`} onChange={(event) => setChosenTokeniser(event.target.value)}>
                {ready.map((item) => (
                  <option key={item.id} value={item.id}>
                    {typeLabel(item.type)}, {formatCount(item.vocab_size)} tokens ({item.id})
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <p className="note">
              This dataset has no ready tokeniser. <Link to={`/tokenisers?dataset=${encodeURIComponent(dataset?.id ?? "")}`}>Make a tokeniser for it</Link>.
            </p>
          )}
        </div>
        <ControlHelp {...datasetHelp.help} />
        {ready.length > 0 && <ControlHelp {...tokeniserHelp.help} />}
        <p className="field__help" id={`${pickerId}-dataset-help`}>Both runs practise on this dataset and use its same held-back text for comparison. Use the built-in sample to match the reference setup.</p>
        <p className="field__help" id={`${pickerId}-tokeniser-help`}>The pairs start from the Tiny preset and read their tokens from this tokeniser. In the tokeniser comparison, choose a separate tokeniser for each run.</p>
        <p className="field__help">
          {ready.some((item) => item.type === "char")
            ? "The reference baseline uses a character tokeniser, so the shared picker starts with one when available."
            : "No character tokeniser is ready for this dataset. The reference baseline uses characters."}
        </p>
        <UnavailableDatasets items={notReady} />
        <p className={ahead ? "note" : "field__help"}>
          {ahead ? (
            <>
              Both runs will queue behind run {shortId(ahead)}, the baseline first. <Link to={`/runs/${ahead.id}`}>Watch run {shortId(ahead)}</Link>
            </>
          ) : (
            "Nothing is training, so the baseline starts at once and the variant waits behind it."
          )}
        </p>
      </div>
      {list}
      <RunTrainingByHand stage="comparison" />
    </div>
  );
}
