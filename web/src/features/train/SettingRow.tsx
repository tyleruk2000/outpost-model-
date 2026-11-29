/**
 * One setting of the Train form: its label and control, its help beside it, what goes
 * wrong when it is set too low or too high (while it has focus), and any problem with
 * what was typed or refusal from the server about it.
 */

import { type ReactNode, useState } from "react";
import { ApiError } from "../../api/client";
import type { SettingField } from "../../api/types";
import { formatCount } from "../../components/format";

export interface SettingRowProps {
  field: SettingField;
  /** The id the control carries, so the label names it. */
  inputId: string;
  helpId: string;
  problemId: string;
  /** What is wrong with the value typed, checked as it is typed. */
  problem?: string | undefined;
  /** The server's refusal, when it is about this setting. */
  refusal?: unknown;
  children: ReactNode;
}

function limit(value: number): string {
  return Number.isInteger(value) ? formatCount(value) : String(value);
}

const PLAIN_HELP: Record<string, string> = {
  n_layer: "Layers are repeated processing stages. More stages add work and weights.",
  n_head: "Heads are parallel ways of mixing information from earlier tokens within each layer.",
  n_embd: "Width is how many numbers describe a token at each stage, not how many words it knows.",
  block_size: "Context length is the most tokens the model can read together, not a reply-length limit.",
  dropout: "A fraction of intermediate values is randomly left out during training; 0 disables this.",
  batch_size: "A batch is the group of text sequences used for one weight update.",
  steps: "A training step makes one weight update. This is not a count of sentences or complete reads of the dataset.",
  learning_rate: "This scales each weight adjustment. A larger value does not necessarily learn faster.",
  warmup_steps: "Warm-up increases the learning rate gradually over these initial updates.",
  weight_decay: "This gently shrinks weights during updates; 0 disables the shrinkage.",
  grad_clip: "Gradients describe how changing weights would change loss. This caps their combined size before the update.",
  seed: "The starting number for repeatable random choices. Keep it the same when comparing one setting.",
  eval_interval: "Every this many steps, measure training and held-back validation loss without updating weights.",
  checkpoint_interval: "Every this many steps, save weights and the state needed to continue training.",
  snapshot_interval: "Snapshots save weights for inspection and generation, without the full state for continuing training.",
  sample_prompt: "The opening text used to generate example continuations during evaluations. It is not an instruction the model has been taught to obey.",
  device: "Choose which processor does the training: CPU, or an available graphics processor. Auto chooses for you.",
};

export function SettingRow({ field, inputId, helpId, problemId, problem, refusal, children }: SettingRowProps) {
  const [focused, setFocused] = useState(false);
  const numeric = field.type === "int" || field.type === "float";
  const range = numeric && field.min !== null && field.max !== null ? `${limit(field.min)} to ${limit(field.max)}` : null;
  return (
    <div
      className={`setting${problem ? " setting--problem" : ""}`}
      onFocus={() => setFocused(true)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFocused(false);
      }}
    >
      <div className="setting__control">
        <div className="setting__label-row">
          <label className="field__label" htmlFor={inputId}>
            {field.label}
          </label>
          {range ? <span className="setting__range">{range}</span> : null}
        </div>
        {children}
        {problem ? (
          <p className="setting__problem" id={problemId}>
            {problem}
          </p>
        ) : null}
        {refusal ? (
          <div className="setting__refusal" role="alert">
            <p>{refusal instanceof Error ? refusal.message : "The server refused this setting."}</p>
            {refusal instanceof ApiError && refusal.hint ? <p className="setting__refusal-hint">{refusal.hint}</p> : null}
          </div>
        ) : null}
      </div>
      <div className="setting__about">
        <p className="field__help" id={helpId}>
          {PLAIN_HELP[field.name] ? <>{PLAIN_HELP[field.name]} </> : null}<span>{field.help}</span>
        </p>
        {focused ? (
          numeric ? (
            <dl className="setting__limits">
              <dt>Too low</dt>
              <dd>{field.too_low}</dd>
              <dt>Too high</dt>
              <dd>{field.too_high}</dd>
            </dl>
          ) : (
            <div className="setting__limits">
              <p>{field.too_low}</p>
              <p>{field.too_high}</p>
            </div>
          )
        ) : null}
      </div>
    </div>
  );
}
