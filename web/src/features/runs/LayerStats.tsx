/**
 * Every parameter tensor's weights and gradients at the evaluations: for the one
 * chosen, its norms over the run and its histograms at the chosen evaluation; for all
 * of them, a table of their norms at that evaluation.
 */

import { memo, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { LayerStat, RunEvalRow } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { formatValue } from "../../components/chart";
import type { EvaluationSelection } from "./RunCharts";
import { formatCount } from "../../components/format";
import { Histogram } from "../../components/Histogram";
import { LineChart, type ChartMarker } from "../../components/LineChart";
import { partNumber } from "../../components/partNumbers";

/**
 * Which part of the model a parameter belongs to, from its name (`model/gpt.py`).
 * Blocks are numbered from 0, as the raw names count them: `blocks.0` is block 0
 * (`partNumbers.ts`).
 */
export function partOf(name: string): string {
  const block = /^blocks\.(\d+)\./.exec(name);
  if (block) return `Block ${partNumber(Number(block[1]))}`;
  if (name.startsWith("tok_emb") || name.startsWith("pos_emb")) return "Embeddings";
  if (name.startsWith("ln_f")) return "Final layer norm";
  return "Other";
}

const WIDTH = "one number for each number in a token's vector";
const BLOCK_PARTS: Record<string, [string, string]> = {
  "ln_1.weight": ["layer norm before attention", `its scale, ${WIDTH}`],
  "ln_1.bias": ["layer norm before attention", `its shift, ${WIDTH}`],
  "attn.qkv.weight": ["attention", "the matrix that makes each position's query, key and value, all three in one"],
  "attn.qkv.bias": ["attention", "the numbers added after the query, key and value matrix"],
  "attn.proj.weight": ["attention", "the matrix that mixes the heads' joined results into one vector per position"],
  "attn.proj.bias": ["attention", "the numbers added after the heads' results are mixed"],
  "ln_2.weight": ["layer norm before the feed-forward network", `its scale, ${WIDTH}`],
  "ln_2.bias": ["layer norm before the feed-forward network", `its shift, ${WIDTH}`],
  "mlp.fc.weight": ["feed-forward network (MLP)", "its first layer, which widens each vector to four times the width"],
  "mlp.fc.bias": ["feed-forward network (MLP)", "the numbers added after its first layer, which widens each vector to four times the width"],
  "mlp.proj.weight": ["feed-forward network (MLP)", "its second layer, which brings each vector back to the model's width"],
  "mlp.proj.bias": ["feed-forward network (MLP)", "the numbers added after its second layer"],
};
const WHOLE_MODEL: Record<string, string> = {
  "tok_emb.weight": "the token embedding table: one row of numbers per vocabulary entry (with tied weights, also the output layer)",
  "pos_emb.weight": "the position embedding table: one row of numbers per place in the window",
  "head.weight": "the output layer: turns each position's vector into one score per vocabulary entry",
  "ln_f.weight": `the final layer norm's scale, ${WIDTH}`,
  "ln_f.bias": `the final layer norm's shift, ${WIDTH}`,
};

/**
 * A raw parameter name of the hand-written GPT in plain words, from the modules that
 * make it in `server/modellab/model/gpt.py` (`GPT`, `Block`, `CausalSelfAttention`,
 * `MLP`); null for a name it does not know, such as another model's.
 */
export function parameterGloss(name: string): string | null {
  const whole = WHOLE_MODEL[name];
  if (whole) return whole;
  const block = /^blocks\.(\d+)\.(.+)$/.exec(name);
  const part = block ? BLOCK_PARTS[block[2] as string] : undefined;
  return block && part ? `block ${partNumber(Number(block[1]))}, ${part[0]}: ${part[1]}` : null;
}

function groupByPart(names: string[]): [string, string[]][] {
  const groups = new Map<string, string[]>();
  for (const name of names) {
    const part = partOf(name);
    groups.set(part, [...(groups.get(part) ?? []), name]);
  }
  return [...groups];
}

/** The parameter shown first: the first block's attention projection if there is one, else the first. */
function defaultParameter(names: string[]): string | undefined {
  return names.find((name) => name.endsWith("attn.qkv.weight")) ?? names[0];
}

export const LayerStats = memo(function LayerStats({ evals, selectedMarkers, selection }: {
  evals: RunEvalRow[]; selectedMarkers?: ChartMarker[]; selection?: EvaluationSelection;
}) {
  const pickerId = useId();
  const sliderId = useId();
  const slider = useRef<HTMLInputElement>(null);
  const focusStep = useRef<number | undefined>(undefined);
  const selectedStep = selection?.step;
  useLayoutEffect(() => {
    const requested = focusStep.current;
    if (requested === undefined) return;
    focusStep.current = undefined;
    if (requested === selectedStep) slider.current?.focus();
  }, [selectedStep]);
  const latest = useMemo(() => evals.findLast(row => row.layers.length), [evals]);
  const names = useMemo(() => latest?.layers.map(layer => layer.name) ?? [], [latest]);
  const [chosenName, setChosenName] = useState<string | null>(null);
  // null follows the latest evaluation.
  const [chosenEval, setChosenEval] = useState<number | null>(null);
  const name = chosenName !== null && names.includes(chosenName) ? chosenName : defaultParameter(names);
  const last = evals.length - 1;
  const index = selection ? evals.findIndex(row => row.step === selection.step)
    : chosenEval === null ? last : Math.min(chosenEval, last);

  const series = useMemo(() => {
    const find = (row: RunEvalRow) => row.layers.find((layer) => layer.name === name);
    const weights = evals.flatMap((row) => {
      const layer = find(row);
      return layer ? [{ x: row.step, y: layer.weight_norm }] : [];
    });
    const grads = evals.flatMap((row) => {
      const layer = find(row);
      return row.step > 0 && layer && layer.grad_norm !== null ? [{ x: row.step, y: layer.grad_norm }] : [];
    });
    return {
      weights: [{ name: "Weight norm", points: weights, colour: 1, dots: true }],
      grads: [{ name: "Gradient norm after clipping", points: grads, colour: 7, dots: true }],
    };
  }, [evals, name]);

  const step = selection?.step ?? evals[index]?.step;
  if (step === undefined) {
    return <p className="run-chart__note">An evaluation records each parameter’s weights and any gradient left by the preceding update. The initial weights have no preceding update.</p>;
  }
  const row = evals[index];
  if (!row || !row.layers.length || name === undefined) return <div className="layers">
    <p role="status">No layer statistics were recorded at step {formatCount(step)}.</p>
    {selection && latest && <div>
      <button type="button" className="button button--small" data-no-explain="selection" onClick={() => {
        focusStep.current = latest.step;
        selection.select(latest.step);
      }}>
        Read the latest recorded evaluation
      </button>
    </div>}
  </div>;
  const layer = row.layers.find((item) => item.name === name);
  const markers = [{ x: row.step, label: "the evaluation shown below" }];
  const linkedMarkers = selection ? [{ x: row.step, label: "Selected step" }] : selectedMarkers;

  return (
    <div className="layers">
      <div className="layers__controls">
        <Explained id="runs.layers.parameter">
          {control => <div className="field">
          <label className="field__label" htmlFor={pickerId}>
            Parameter
          </label>
          <select {...control} id={pickerId} className="field__input field__input--mono" value={name} onChange={(event) => setChosenName(event.target.value)}>
            {groupByPart(names).map(([part, members]) => (
              <optgroup key={part} label={part}>
                {members.map((member) => (
                  <option key={member} value={member}>
                    {member}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </div>}
        </Explained>
        <Explained id="runs.layers.evaluation">
          {control => <div className="field layers__eval">
          <label className="field__label" htmlFor={sliderId}>
            Evaluation
          </label>
          <span className="field__help">step {formatCount(row.step)} ({index + 1} of {evals.length})</span>
          <input
            {...control}
            id={sliderId}
            ref={slider}
            className="layers__slider"
            type="range"
            min={0}
            max={last}
            step={1}
            value={index}
            aria-valuetext={`Step ${row.step}`}
            onChange={(event) => {
              const value = Number(event.target.value);
              const evaluation = evals[value];
              if (selection && evaluation) selection.select(evaluation.step);
              else setChosenEval(value >= last ? null : value);
            }}
          />
        </div>}
        </Explained>
      </div>
      {parameterGloss(name) && <p className="run-chart__note layers__gloss-line" data-testid="parameter-gloss">
        <code>{name}</code>: {parameterGloss(name)}.</p>}
      {selection && <p className="run-chart__note">This is the same step as the Loss selection. Try another recorded step with the same parameter to see what moved.</p>}
      <p className="run-chart__note">These charts show <code>{name}</code> when each evaluation was recorded.
        The gradient is from the preceding training update, after any clipping. Evaluation leaves it unchanged.</p>
      <div className="run-chart-pair">
        <LineChart series={series.weights} xLabel="Step" yLabel="Weight norm" markers={selection ? undefined : markers}
          selectedMarkers={linkedMarkers} selectedX={selection?.step} labelMarkers={false} height={160} />
        <LineChart series={series.grads} xLabel="Step" yLabel="Gradient norm after clipping" markers={selection ? undefined : markers}
          selectedMarkers={linkedMarkers} selectedX={selection?.step} labelMarkers={false} logY={!selectedMarkers} height={160} />
      </div>
      {layer ? (
        <div className="run-chart-pair">
          <div className="layers__hist">
            <h3 className="layers__hist-title">Weights at step {formatCount(row.step)}</h3>
            <Histogram histogram={layer.weight_hist} label={`Weights of ${name} at step ${row.step}`} colour={1} />
          </div>
          <div className="layers__hist">
            <h3 className="layers__hist-title">Gradient from the preceding update</h3>
            {row.step > 0 && layer.grad_hist ? (
              <Histogram histogram={layer.grad_hist} label={`Gradient of ${name} after clipping, update ending at step ${row.step}`} colour={7} />
            ) : (
              <p className="run-chart__note">{row.step === 0 ? "The initial weights have no preceding update or gradient."
                : "This parameter had no gradient in the preceding update."}</p>
            )}
          </div>
        </div>
      ) : <p className="run-chart__note">This parameter has no layer statistics at step {formatCount(row.step)}. Choose a parameter in the table.</p>}
      <LayerTable layers={row.layers} chosen={name} step={row.step} onChoose={setChosenName} />
    </div>
  );
});

function LayerTable({ layers, chosen, step, onChoose }: { layers: LayerStat[]; chosen: string; step: number; onChoose: (name: string) => void }) {
  const highestWeight = Math.max(...layers.map((layer) => layer.weight_norm), 0);
  return (
    <div className="table-scroll">
      <table className="data-table layers__table">
        <caption className="visually-hidden">Parameter weight norms at evaluation step {step} and gradient norms from the preceding update</caption>
        <thead>
          <tr>
            <th scope="col">Parameter at step {formatCount(step)}</th>
            <th scope="col" className="data-table__num">
              Weight norm
            </th>
            <th scope="col" className="data-table__num">
              Preceding update's gradient norm after clipping
            </th>
          </tr>
        </thead>
        <tbody>
          {layers.map((layer) => (
            <tr key={layer.name} className={layer.name === chosen ? "data-table__row--new" : undefined}>
              <th scope="row" className="data-table__mono">
                <button type="button" className="layers__choose" data-no-explain="selection" aria-pressed={layer.name === chosen} onClick={() => onChoose(layer.name)}>
                  {layer.name}
                </button>
                {parameterGloss(layer.name) && <span className="layers__gloss">{parameterGloss(layer.name)}</span>}
              </th>
              <td className="data-table__num">
                <span className="layers__bar" aria-hidden="true">
                  <span className="layers__bar-fill" style={{ inlineSize: `${highestWeight > 0 ? (layer.weight_norm / highestWeight) * 100 : 0}%` }} />
                </span>
                <span className="layers__value">{formatValue(layer.weight_norm)}</span>
              </td>
              <td className="data-table__num">{step === 0 ? "No preceding update"
                : layer.grad_norm === null ? "No gradient" : formatValue(layer.grad_norm)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
