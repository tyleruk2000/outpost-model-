/**
 * The settings of a new run, generated from the kind's own form (`settings.fields`):
 * a control per field with its help beside it, preset buttons that fill the model's
 * shape, the "Break it" switches, an estimate of what the settings will train (asked of
 * the server as the settings change), and Start, or Add to the queue while another run
 * trains.
 *
 * Every value is checked against its field's limits as it is typed; the server checks
 * again when the run starts, and a refusal is shown beside the setting it is about,
 * or by the Start button when it is about the run as a whole.
 */

import { hashKey, keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useEffect, useId, useMemo, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { runsQuery, systemQuery } from "../../api/queries";
import type { DatasetInfo, Device, KindInfo, RunInfo, SettingField, TokeniserInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { ReadyDatasetOption, UnavailableDatasets } from "../../components/DatasetPickerOptions";
import { ErrorState } from "../../components/StateViews";
import { typeLabel } from "../../api/tokeniserQueries";
import { useDebounced } from "../../components/useDebounced";
import { BreakIt } from "./BreakIt";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { trainControlId } from "../../content/controls";
import { Estimate } from "./Estimate";
import { RuntimeMemorySummary } from "./MemoryEstimate";
import { SchedulePreviewChart } from "./SchedulePreview";
import { TrainingDiagrams, TrainingShapeFlow } from "./TrainingDiagrams";
import { autoReason, type TrainingShape } from "./estimateHelpers";
import { buildConfig, type FormValues, formProblems, initialValue, isEditable, matchingPreset, parseField, refusalField, trainFieldId, twentySnapshots } from "./form";
import { estimateQuery, startRun } from "../../api/trainQueries";
import { ordinal, queuePlace, shortId } from "./queue";
import { locationsQuery } from "../../api/locationQueries";
import { SettingRow } from "./SettingRow";

const INPUT_GROUP = "What to learn from";
const TOKEN_READ_LABELS: Record<string, string> = { auto: "Automatic", mapped: "Read token windows from disk" };

/** How the GPT's settings are grouped on the form. Fields a kind has that are not here go last; switches go in their own group. */
const GROUPS: { title: string; names: string[] }[] = [
  { title: INPUT_GROUP, names: ["dataset_id", "tokeniser_id"] },
  { title: "The model", names: ["n_layer", "n_head", "n_embd", "block_size", "dropout"] },
  { title: "Training", names: ["batch_size", "steps", "learning_rate", "warmup_steps", "weight_decay", "grad_clip", "seed"] },
  { title: "Evaluations, checkpoints and snapshots", names: ["eval_interval", "checkpoint_interval", "save_initial", "snapshot_interval", "sample_prompt"] },
  { title: "Where it runs", names: ["device"] },
];

/** How long the settings must stay unchanged before the server is asked for an estimate. */
const ESTIMATE_DELAY_MS = 250;

function presetLabel(name: string): string {
  return name.charAt(0).toUpperCase() + name.slice(1);
}

export interface TrainFormProps {
  kind: KindInfo;
  /** The datasets that are ready to train on. */
  datasets: DatasetInfo[];
  /** The datasets that are not ready (still building, or failed). */
  notReady: DatasetInfo[];
  tokenisers: TokeniserInfo[];
}

export function TrainForm({ kind, datasets, notReady, tokenisers }: TrainFormProps) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const system = useQuery(systemQuery);
  const runs = useQuery(runsQuery);
  const formId = useId();
  const form = useRef<HTMLFormElement>(null);
  const { hash } = useLocation();
  const { fields, presets } = kind.settings;
  const locations = useQuery({ ...locationsQuery, enabled: fields.some((field) => field.name === "token_location_id" || field.name === "checkpoint_location_id") });
  // The route can open before its dataset, tokeniser and model-kind data arrive.
  // Resolve the bookmark once the form has mounted, and when a new bookmark opens.
  useEffect(() => {
    const field = fields.find(({ name }) => `#${encodeURIComponent(trainFieldId(name))}` === hash);
    if (!field) return;
    const control = document.getElementById(trainFieldId(field.name));
    if (!control || !form.current?.contains(control)) return;
    control.focus({ preventScroll: true });
    control.scrollIntoView?.({ block: "center" });
  }, [fields, hash]);
  // A field named in the address (`/train?learning_rate=0.0003`, as a failed run links
  // here) starts with that value; every other field with its default.
  const [params] = useSearchParams();
  const [typed, setTyped] = useState<FormValues>(() =>
    Object.fromEntries(fields.map((field) => [field.name, params.get(field.name) ?? initialValue(field)])),
  );
  // Every setting past the dataset, tokeniser and preset is one action away, so the form
  // opens on what to choose and Start. A link that sets one of them opens them all.
  const [moreOpened, setMoreOpened] = useState(() =>
    fields.some((field) => field.name !== "dataset_id" && field.name !== "tokeniser_id" && params.has(field.name)));

  const start = useMutation({
    mutationFn: startRun,
    onSuccess: (run: RunInfo) => {
      client.setQueryData(["runs", run.id], run);
      void client.invalidateQueries({ queryKey: ["runs"] });
      navigate(`/runs/${run.id}`);
      // The form is long and the run's status is at the top of its page; without this
      // the run would open scrolled to where Start was.
      document.documentElement.scrollTop = 0;
    },
    onError: (error) => {
      // A refusal about the queue means the list of runs is out of date.
      if (error instanceof ApiError && error.status === 409) void client.invalidateQueries({ queryKey: ["runs"] });
    },
  });

  // The dataset and tokeniser chosen, if they are still there; otherwise the newest.
  const dataset = datasets.find((item) => item.id === typed.dataset_id) ?? datasets[0];
  const ready = tokenisers.filter((item) => item.dataset_id === dataset?.id && item.status === "ready");
  const tokeniser = ready.find((item) => item.id === typed.tokeniser_id) ?? ready[0];
  const values: FormValues = { ...typed, dataset_id: dataset?.id ?? "", tokeniser_id: tokeniser?.id ?? "" };

  const problems = formProblems(fields, values);
  const hasProblems = Object.keys(problems).length > 0;
  const refusedField = start.isError ? refusalField(start.error, fields) : null;
  const queue = queuePlace(runs.data);

  // The server estimates the settings as they are, once they have stopped changing for
  // a moment, and only when every one of them is valid.
  const config = hasProblems ? null : buildConfig(fields, values);
  const configText = config === null ? null : JSON.stringify(config);
  const settledText = useDebounced(configText, ESTIMATE_DELAY_MS);
  const settled = useMemo(() => (settledText === null ? null : JSON.parse(settledText)), [settledText]);
  const settledEstimate = estimateQuery(kind.id, settled ?? {});
  const estimate = useQuery({
    ...settledEstimate,
    enabled: config !== null && settled !== null,
    // The last answer stays up while the next is fetched, so the panel does not flicker.
    placeholderData: keepPreviousData,
  });
  const updatingEstimate = config !== null && (
    estimate.isPlaceholderData ||
    hashKey(estimateQuery(kind.id, config).queryKey) !== hashKey(settledEstimate.queryKey)
  );

  const change = (name: string, value: string) => {
    setTyped((current) => ({ ...current, [name]: value }));
    if (start.isError) start.reset();
  };

  const applyPreset = (name: string) => {
    const preset = presets[name] ?? {};
    setTyped((current) => ({ ...current, ...Object.fromEntries(Object.entries(preset).map(([key, value]) => [key, String(value)])) }));
    if (start.isError) start.reset();
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (hasProblems || start.isPending) return;
    start.mutate({ kind: kind.id, config: buildConfig(fields, values) });
  };

  const number = (name: string): number | null => {
    const field = fields.find((item) => item.name === name);
    if (!field) return null;
    const parsed = parseField(field, values[name] ?? "");
    return parsed.ok && typeof parsed.value === "number" && !problems[name] ? parsed.value : null;
  };
  const shapeValues = {
    n_layer: number("n_layer"),
    n_embd: number("n_embd"),
    block_size: number("block_size"),
    batch_size: number("batch_size"),
    steps: number("steps"),
    eval_interval: number("eval_interval"),
  };
  const shape = !hasProblems && Object.values(shapeValues).every((value) => value !== null) ? (shapeValues as TrainingShape) : null;
  // "Auto" means the CPU for a small model and the machine's best device otherwise, as
  // the server decides it (`training/worker.py` `resolve_device`) and the estimate says.
  const best: Device = system.data?.device ?? "cpu";
  const estimated = config === null || estimate.isError ? undefined : estimate.data;
  const currentEstimate = updatingEstimate ? undefined : estimated;
  let runtimeStatus = "A runtime memory estimate is unavailable for these settings.";
  if (!tokeniser) runtimeStatus = "Choose a fitted tokeniser to estimate how much memory the model will use.";
  else if (hasProblems) runtimeStatus = "Correct the marked settings to estimate runtime memory.";
  else if (updatingEstimate || estimate.isPending) runtimeStatus = "Estimating memory for these settings…";
  const parameters = currentEstimate?.parameters ?? null;
  const auto = !values.device || values.device === "auto";
  const device: Device | null = auto ? (currentEstimate?.device ?? null) : (values.device as Device);

  const ids = (name: string) => ({
    inputId: trainFieldId(name),
    helpId: `${formId}-${name}-help`,
    problemId: `${formId}-${name}-problem`,
  });

  const control = (field: SettingField): ReactNode => {
    const { inputId, helpId, problemId } = ids(field.name);
    const problem = problems[field.name];
    const common = {
      id: inputId,
      "aria-describedby": problem ? `${problemId} ${helpId}` : helpId,
      "aria-invalid": problem ? true : false,
    };
    if (field.name === "token_location_id" || field.name === "checkpoint_location_id") {
      return <>
        <select {...common} data-explain={trainControlId("gpt", field.name)} className="field__input" value={values[field.name] ?? "local"} onChange={(event) => change(field.name, event.target.value)}>
          <option value="local">Lab data folder</option>
          {locations.data?.locations.filter((location) => location.id !== "local").map((location) =>
            <option key={location.id} value={location.id} disabled={!location.connected}>{location.name}{location.connected ? "" : " (disconnected)"}</option>)}
        </select>
        {locations.isPending && <span role="status">Checking other locations…</span>}
        {locations.isError && <ErrorState error={locations.error} retry={() => void locations.refetch()} />}
        <Link to="/storage">Manage storage locations</Link>
      </>;
    }
    if (field.name === "dataset_id") {
      return (
        <>
          <select className="field__input" {...common} data-explain={trainControlId("gpt", field.name)} value={values.dataset_id} onChange={(event) => change("dataset_id", event.target.value)}>
            {datasets.map((item) => (
              <ReadyDatasetOption key={item.id} item={item} />
            ))}
          </select>
          <UnavailableDatasets items={notReady} />
        </>
      );
    }
    if (field.name === "tokeniser_id") {
      if (ready.length === 0) {
        return (
          <p className="note" id={inputId} tabIndex={-1}>
            This dataset has no ready tokeniser. <Link to={`/tokenisers?dataset=${encodeURIComponent(dataset?.id ?? "")}`}>Make a tokeniser for it</Link>.
          </p>
        );
      }
      return (
        <select className="field__input" {...common} data-explain={trainControlId("gpt", field.name)} value={values.tokeniser_id} onChange={(event) => change("tokeniser_id", event.target.value)}>
          {ready.map((item) => (
            <option key={item.id} value={item.id}>
              {typeLabel(item.type)}, {formatCount(item.vocab_size)} tokens ({item.id})
            </option>
          ))}
        </select>
      );
    }
    if (field.type === "switch" && !field.removes) {
      return <>
        <input type="checkbox" {...common} data-explain={trainControlId("gpt", field.name)} checked={values[field.name] === "true"} onChange={(event) => change(field.name, String(event.target.checked))} />
        {field.name === "save_initial" && <span className="field__help">
          <Link to="/train/lesson">Short training experiment</Link>{" · "}
          <Link to="/guides/concepts-parameters">What are parameters?</Link>
        </span>}
      </>;
    }
    if (field.type === "choice") {
      // The device field lists only what this computer has, as `/api/system` reports it.
      const available = field.name === "device" ? (field.choices ?? []).filter((choice) => choice === "auto" || system.data?.devices.includes(choice as Device)) : (field.choices ?? []);
      const choiceLabel = (choice: string) => {
        if (field.name === "device" && choice === "auto") return `Auto (${currentEstimate?.device ?? "decided by size"})`;
        if (field.name === "token_read_mode") return TOKEN_READ_LABELS[choice] ?? choice;
        return choice;
      };
      return (
        <>
          <select className={field.name === "token_read_mode" ? "field__input" : "field__input field__input--mono"} {...common} data-explain={trainControlId("gpt", field.name)} value={values[field.name]} onChange={(event) => change(field.name, event.target.value)}>
            {available.map((choice) => (
              <option key={choice} value={choice}>
                {choiceLabel(choice)}
              </option>
            ))}
          </select>
          {field.name === "device" && auto && system.data && currentEstimate ? (
            <span className="field__help" data-testid="auto-device">
              {autoReason(parameters, best)}
            </span>
          ) : null}
        </>
      );
    }
    if (field.type === "text") {
      const text = values[field.name] ?? "";
      return (
        <>
          <textarea
            className="field__input field__input--mono setting__text"
            rows={2}
            {...common}
            data-explain={trainControlId("gpt", field.name)}
            value={text}
            onChange={(event) => change(field.name, event.target.value)}
          />
          {/* Text that is only spaces and line breaks looks empty; say what it holds. */}
          {text !== "" && text.trim() === "" ? (
            <span className="field__help">
              Holds only <code>{text.replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/ /g, "·")}</code> (↵ is a line break).
            </span>
          ) : null}
        </>
      );
    }
    const input = (
      <input
        className="field__input field__input--mono field__input--short"
        type="text"
        inputMode={field.type === "int" ? "numeric" : "decimal"}
        autoComplete="off"
        spellCheck={false}
        {...common}
        data-explain={trainControlId("gpt", field.name)}
        value={values[field.name]}
        onChange={(event) => change(field.name, event.target.value)}
      />
    );
    if (field.name === "snapshot_interval") {
      const steps = number("steps");
      return <TwentySnapshots input={input} steps={steps} blockedId={`${inputId}-twenty`}
        pick={(value) => change(field.name, String(value))} />;
    }
    return input;
  };

  const shown = fields.filter((field) => isEditable(field) && (field.type !== "switch" || !field.removes));
  const switches = fields.filter((field) => field.type === "switch" && field.removes);
  // A field the groups above do not name goes in the group its `group` names, if there
  // is one, else under "Other settings": a new setting appears without changes here.
  const named = new Set(GROUPS.flatMap((group) => group.names));
  const placed = GROUPS.map((group) => ({
    title: group.title,
    names: [...group.names, ...shown.filter((field) => !named.has(field.name) && field.group === group.title).map((field) => field.name)],
  }));
  const grouped = new Set(placed.flatMap((group) => group.names));
  const groups = [...placed, { title: "Other settings", names: shown.map((field) => field.name).filter((name) => !grouped.has(name)) }]
    .map((group) => ({ title: group.title, fields: group.names.map((name) => shown.find((field) => field.name === name)).filter((field): field is SettingField => !!field) }))
    .filter((group) => group.fields.length > 0);

  const preset = matchingPreset(presets, fields, values);
  const generalRefusal = start.isError && refusedField === null ? start.error : null;
  const { ahead, training, waiting } = queue;

  const inputGroup = groups.find(group => group.title === INPUT_GROUP);
  const fieldGroup = (group: typeof groups[number]) => (
    <fieldset key={group.title} className="train__group">
      <legend className="train__group-title">{group.title}</legend>
      {group.fields.map((field) => (
        <SettingRow key={field.name} field={field} {...ids(field.name)} problem={problems[field.name]} refusal={refusedField === field.name ? start.error : null}>
          {control(field)}
        </SettingRow>
      ))}
    </fieldset>
  );

  // Shown whenever one of them needs attention or the address names one (`#field`).
  const inMore = new Set([...groups.filter((group) => group !== inputGroup).flatMap((group) => group.fields), ...switches].map((field) => field.name));
  const moreNeeded = Object.keys(problems).some((name) => inMore.has(name)) || (refusedField !== null && inMore.has(refusedField))
    || [...inMore].some((name) => `#${encodeURIComponent(trainFieldId(name))}` === hash);
  const moreOpen = moreOpened || moreNeeded;

  return (
    <form className="train" ref={form} onSubmit={submit} noValidate>
      <div className="train__setup">
        {inputGroup && fieldGroup(inputGroup)}
        {Object.keys(presets).length > 0 && <fieldset className="train__group">
          <legend className="train__group-title">Model preset</legend>
          <Explained id="train.screen.preset">
            {(control) => <div className="presets">
              <div className="presets__buttons" role="group" aria-label="Presets">
                {Object.keys(presets).map((name) => (
                  <button key={name} type="button" className="button button--small" {...control} aria-pressed={preset === name}
                    onClick={() => applyPreset(name)}>
                    {presetLabel(name)}
                  </button>
                ))}
              </div>
            </div>}
          </Explained>
        </fieldset>}
      </div>
      <div className="train__aside">
        <section className="train__start" aria-labelledby={`${formId}-start`}>
          <h2 id={`${formId}-start`} className="section__title">Before you start training</h2>
          {kind.id === "gpt" && <>
            <RuntimeMemorySummary inference={config === null ? undefined : currentEstimate?.memory?.inference} kind="gpt" status={runtimeStatus} />
            <TrainingShapeFlow batch={shapeValues.batch_size} context={shapeValues.block_size}
              width={number("n_head") === null ? null : shapeValues.n_embd} vocabulary={tokeniser?.vocab_size} />
          </>}
          <ul className="train__start-facts">
            {dataset && <li><strong>Practice text.</strong> {dataset.name}</li>}
            <li>{ahead ? "This adds a run to the queue and opens Runs. The weights update when training starts."
              : "This starts a run, updates the weights and opens Runs."}</li>
            <li>In Runs, check loss on held-back text and open a saved checkpoint.</li>
          </ul>
          {ahead ? (
            <p className="note">
              {waiting.length > 0
                ? `This will queue behind run ${shortId(ahead)}, ${ordinal(waiting.length + 1)} in line, and start when the runs ahead of it end${training ? `; run ${shortId(training)} is training now` : ""}.`
                : `This will queue behind run ${shortId(ahead)}, which is training now, and start when it ends.`}{" "}
              Only one run trains at a time.{" "}
              <Link to={`/runs/${(training ?? ahead).id}`}>Watch run {shortId(training ?? ahead)}</Link>
            </p>
          ) : null}
          <div className="train__actions">
            <Explained action="train.screen.start">
              {(control) => <button type="submit" className="button button--primary" {...control} disabled={hasProblems || !tokeniser || start.isPending}>
                {start.isPending ? "Starting…" : ahead ? "Add to the queue" : "Start training"}
              </button>}
            </Explained>
            {hasProblems ? <span className="train__blocked">Correct the settings marked first.</span> : null}
          </div>
          {generalRefusal ? <ErrorState error={generalRefusal} /> : null}
        </section>
        <Estimate
          shape={shape}
          vocabSize={tokeniser?.vocab_size ?? null}
          estimate={estimated}
          error={estimate.isError && !updatingEstimate ? estimate.error : null}
          device={device}
          autoNote={auto && system.data && currentEstimate ? autoReason(parameters, best) : null}
          updating={updatingEstimate}
        />
      </div>
      <details className="train__more" open={moreOpen} onToggle={(event) => setMoreOpened(event.currentTarget.open)}>
        <summary className="train__more-summary">
          <span className="train__more-title">Every setting, one line each</span>
          <span className="train__more-hint">The preset filled them all in. Inside: {groups.filter((group) => group !== inputGroup).map((group) => group.title.toLowerCase()).join(", ")}{switches.length ? ", the learning-rate schedule and Break it" : ""}, with a picture of how a layer fits into a prediction. Each setting’s full explanation is behind its ? button.</span>
        </summary>
      <div className="train__groups">
        {kind.id === "gpt" && <TrainingDiagrams layers={shapeValues.n_layer} heads={number("n_head")} width={shapeValues.n_embd} context={shapeValues.block_size} steps={shapeValues.steps} vocabSize={tokeniser?.vocab_size} values={values} tokeniser={tokeniser} />}
        {groups.filter(group => group !== inputGroup).map(fieldGroup)}
        {["learning_rate", "warmup_steps", "steps"].every(name => fields.some(field => field.name === name)) &&
          <SchedulePreviewChart learningRate={number("learning_rate")} warmupSteps={number("warmup_steps")} steps={number("steps")}
            problems={["learning_rate", "warmup_steps", "steps"].flatMap(name => problems[name]
              ? [`${fields.find(field => field.name === name)?.label ?? name}: ${problems[name]}`] : [])} />}
        <BreakIt fields={switches} values={values} onChange={change} idPrefix={formId} />
      </div>
      </details>
    </form>
  );
}

/**
 * The Snapshot every field with its "About 20 across the run" button, and that
 * button's own explanation (`train.screen.twenty_snapshots`) after them.
 */
function TwentySnapshots({ input, steps, blockedId, pick }: {
  input: ReactNode; steps: number | null; blockedId: string; pick: (value: number) => void;
}) {
  const { control, help } = useExplained("train.screen.twenty_snapshots", "action");
  return (
    <>
      <span className="setting__with-action">
        {input}
        <button
          type="button"
          className="button button--small"
          {...control}
          data-action="train.screen.twenty_snapshots"
          disabled={steps === null}
          aria-describedby={steps === null ? `${help.describedId} ${blockedId}` : help.describedId}
          onClick={() => steps !== null && pick(twentySnapshots(steps))}
        >
          About 20 across the run
        </button>
      </span>
      {steps === null ? (
        <span className="field__help" id={blockedId}>
          Correct the training steps to work out about 20 across the run.
        </span>
      ) : null}
      <ControlHelp {...help} />
    </>
  );
}
