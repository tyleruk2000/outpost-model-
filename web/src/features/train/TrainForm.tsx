/**
 * The settings of a new run, generated from the kind's own form (`settings.fields`):
 * a control per field with its help beside it, preset buttons that fill the model's
 * shape, an estimate of what the settings will train, and Start.
 *
 * Every value is checked against its field's limits as it is typed; the server checks
 * again when the run starts, and a refusal is shown beside the setting it is about,
 * or by the Start button when it is about the run as a whole.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useId, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { activeRun, runsQuery, systemQuery } from "../../api/queries";
import type { DatasetInfo, Device, KindInfo, RunInfo, SettingField, TokeniserInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState } from "../../components/StateViews";
import { typeLabel } from "../tokenisers/queries";
import { Estimate } from "./Estimate";
import { autoDevice, autoReason, parameterCount } from "./estimate";
import { buildConfig, type FormValues, formProblems, initialValue, isEditable, matchingPreset, parseField, refusalField } from "./form";
import { startRun } from "./queries";
import { SettingRow } from "./SettingRow";

/** How the GPT's settings are grouped on the form. Fields a kind has that are not here go last. */
const GROUPS: { title: string; names: string[] }[] = [
  { title: "What to learn from", names: ["dataset_id", "tokeniser_id"] },
  { title: "The model", names: ["n_layer", "n_head", "n_embd", "block_size", "dropout"] },
  { title: "Training", names: ["batch_size", "steps", "learning_rate", "warmup_steps", "weight_decay", "grad_clip", "seed"] },
  { title: "Evaluations and checkpoints", names: ["eval_interval", "checkpoint_interval", "sample_prompt"] },
  { title: "Where it runs", names: ["device"] },
];

/** The settings presets fill, so the preset buttons sit with them. */
const PRESET_GROUP = "The model";

function presetLabel(name: string): string {
  return name.charAt(0).toUpperCase() + name.slice(1);
}

function presetSummary(preset: Record<string, number | string>): string {
  const parts = [];
  if (preset.n_layer !== undefined) parts.push(`${preset.n_layer} layers`);
  if (preset.n_head !== undefined) parts.push(`${preset.n_head} heads`);
  if (preset.n_embd !== undefined) parts.push(`width ${preset.n_embd}`);
  if (preset.block_size !== undefined) parts.push(`context ${preset.block_size}`);
  if (preset.learning_rate !== undefined) parts.push(`learning rate ${preset.learning_rate}`);
  return parts.join(", ");
}

export interface TrainFormProps {
  kind: KindInfo;
  datasets: DatasetInfo[];
  tokenisers: TokeniserInfo[];
}

export function TrainForm({ kind, datasets, tokenisers }: TrainFormProps) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const system = useQuery(systemQuery);
  const runs = useQuery(runsQuery);
  const formId = useId();
  const { fields, presets } = kind.settings;
  // A field named in the address (`/train?learning_rate=0.0003`, as a failed run links
  // here) starts with that value; every other field with its default.
  const [params] = useSearchParams();
  const [typed, setTyped] = useState<FormValues>(() =>
    Object.fromEntries(fields.map((field) => [field.name, params.get(field.name) ?? initialValue(field)])),
  );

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
      // The run in the way may not be in the list yet.
      if (error instanceof ApiError && error.code === "run_in_progress") void client.invalidateQueries({ queryKey: ["runs"] });
    },
  });

  // The dataset and tokeniser chosen, if they are still there; otherwise the newest.
  const dataset = datasets.find((item) => item.id === typed.dataset_id) ?? datasets[0];
  const ready = tokenisers.filter((item) => item.dataset_id === dataset?.id && item.status === "ready");
  const tokeniser = ready.find((item) => item.id === typed.tokeniser_id) ?? ready[0];
  const values: FormValues = { ...typed, dataset_id: dataset?.id ?? "", tokeniser_id: tokeniser?.id ?? "" };

  const problems = formProblems(fields, values);
  const refusedField = start.isError ? refusalField(start.error, fields) : null;
  const running = activeRun(runs.data);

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
    if (Object.keys(problems).length > 0 || start.isPending) return;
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
  const shape = Object.values(shapeValues).every((value) => value !== null) ? (shapeValues as Record<keyof typeof shapeValues, number>) : null;
  // "Auto" means the CPU for a small model and the machine's best device otherwise, as
  // the server decides it (`training/worker.py` `resolve_device`).
  const best: Device = system.data?.device ?? "cpu";
  const parameters = shape && tokeniser ? parameterCount({ ...shape, vocab_size: tokeniser.vocab_size }) : null;
  const auto = !values.device || values.device === "auto";
  const device: Device = auto ? autoDevice(parameters, best) : (values.device as Device);

  const ids = (name: string) => ({
    inputId: `${formId}-${name}`,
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
    if (!isEditable(field)) {
      // A type this form has no control for yet: show the value the run will use.
      return (
        <output className="field__input field__input--mono field__input--short" id={inputId} aria-describedby={helpId}>
          {initialValue(field)}
        </output>
      );
    }
    if (field.name === "dataset_id") {
      return (
        <select className="field__input" {...common} value={values.dataset_id} onChange={(event) => change("dataset_id", event.target.value)}>
          {datasets.map((item) => (
            <option key={item.id} value={item.id}>
              {item.name} ({formatCount(item.train_chars)} training characters)
            </option>
          ))}
        </select>
      );
    }
    if (field.name === "tokeniser_id") {
      if (ready.length === 0) {
        return (
          <p className="note" id={inputId}>
            This dataset has no ready tokeniser. <Link to={`/tokenisers?dataset=${encodeURIComponent(dataset?.id ?? "")}`}>Make a tokeniser for it</Link>.
          </p>
        );
      }
      return (
        <select className="field__input" {...common} value={values.tokeniser_id} onChange={(event) => change("tokeniser_id", event.target.value)}>
          {ready.map((item) => (
            <option key={item.id} value={item.id}>
              {typeLabel(item.type)}, {formatCount(item.vocab_size)} tokens ({item.id})
            </option>
          ))}
        </select>
      );
    }
    if (field.type === "choice") {
      // The device field lists only what this computer has, as `/api/system` reports it.
      const available = field.name === "device" ? (field.choices ?? []).filter((choice) => choice === "auto" || system.data?.devices.includes(choice as Device)) : (field.choices ?? []);
      return (
        <>
          <select className="field__input field__input--mono" {...common} value={values[field.name]} onChange={(event) => change(field.name, event.target.value)}>
            {available.map((choice) => (
              <option key={choice} value={choice}>
                {field.name === "device" && choice === "auto" ? `Auto (${system.data ? autoDevice(parameters, best) : "decided by size"})` : choice}
              </option>
            ))}
          </select>
          {field.name === "device" && auto && system.data ? (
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
    return (
      <input
        className="field__input field__input--mono field__input--short"
        type="text"
        inputMode={field.type === "int" ? "numeric" : "decimal"}
        autoComplete="off"
        spellCheck={false}
        {...common}
        value={values[field.name]}
        onChange={(event) => change(field.name, event.target.value)}
      />
    );
  };

  const grouped = new Set(GROUPS.flatMap((group) => group.names));
  const groups = [...GROUPS, { title: "Other settings", names: fields.map((field) => field.name).filter((name) => !grouped.has(name)) }]
    .map((group) => ({ title: group.title, fields: group.names.map((name) => fields.find((field) => field.name === name)).filter((field): field is SettingField => !!field) }))
    .filter((group) => group.fields.length > 0);

  const preset = matchingPreset(presets, fields, values);
  const hasProblems = Object.keys(problems).length > 0;
  const generalRefusal = start.isError && refusedField === null ? start.error : null;

  return (
    <form className="train" onSubmit={submit} noValidate>
      <div className="train__groups">
        {groups.map((group) => (
          <fieldset key={group.title} className="train__group">
            <legend className="train__group-title">{group.title}</legend>
            {group.title === PRESET_GROUP && Object.keys(presets).length > 0 ? (
              <div className="presets">
                <div className="presets__buttons" role="group" aria-label="Presets">
                  {Object.entries(presets).map(([name, values]) => (
                    <button key={name} type="button" className="button button--small" aria-pressed={preset === name} title={presetSummary(values)} onClick={() => applyPreset(name)}>
                      {presetLabel(name)}
                    </button>
                  ))}
                </div>
                <p className="presets__help">A preset fills in the model's shape and a learning rate to suit it; every field can still be changed.</p>
              </div>
            ) : null}
            {group.fields.map((field) => (
              <SettingRow key={field.name} field={field} {...ids(field.name)} problem={problems[field.name]} refusal={refusedField === field.name ? start.error : null}>
                {control(field)}
              </SettingRow>
            ))}
          </fieldset>
        ))}
      </div>
      <div className="train__aside">
        <Estimate shape={shape} vocabSize={tokeniser?.vocab_size ?? null} device={device} autoNote={auto && system.data ? autoReason(parameters, best) : null} />
        {running ? (
          <p className="note">
            Run {running.id.slice(0, 6)} is training; only one run trains at a time. <Link to={`/runs/${running.id}`}>Watch run {running.id.slice(0, 6)}</Link>
          </p>
        ) : null}
        <div className="train__actions">
          <button type="submit" className="button button--primary" disabled={hasProblems || !tokeniser || start.isPending}>
            {start.isPending ? "Starting…" : "Start training"}
          </button>
          {hasProblems ? <span className="train__blocked">Correct the settings marked first.</span> : null}
        </div>
        {generalRefusal ? <ErrorState error={generalRefusal} /> : null}
      </div>
    </form>
  );
}
