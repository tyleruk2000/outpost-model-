/**
 * The sample written at each evaluation, with a slider over the evaluations and Play
 * to step through them: the text turning from noise into something like words.
 * At the latest evaluation it follows new ones as they arrive.
 */

import { memo, useEffect, useId, useState } from "react";
import type { RunEvalRow } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { ReproduceThis } from "../../components/ReproduceThis";
import { formatCount } from "../../components/format";
import { formatLoss } from "../../api/runQueries";

/** How long each evaluation's sample stays on screen while playing. */
export const PLAY_MS = 900;

export interface SampleViewerProps {
  evals: RunEvalRow[];
  prompt: string;
}

/** The prompt as it can be seen: line breaks and tabs shown as symbols. */
function visiblePrompt(prompt: string): string {
  return prompt.replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

export const SampleViewer = memo(function SampleViewer({ evals, prompt }: SampleViewerProps) {
  // null follows the latest evaluation; a number holds one in place.
  const [chosen, setChosen] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const sliderId = useId();
  const last = evals.length - 1;
  const index = chosen === null ? last : Math.min(chosen, last);

  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => {
      if (index >= last) {
        setPlaying(false);
        setChosen(null);
      } else {
        setChosen(index + 1 >= last ? null : index + 1);
      }
    }, PLAY_MS);
    return () => clearTimeout(timer);
  }, [playing, index, last]);

  if (evals.length === 0) {
    return <p className="run-chart__note">The first sample is written at the first evaluation.</p>;
  }
  const row = evals[index] as RunEvalRow;
  const choose = (value: number) => {
    setPlaying(false);
    setChosen(value >= last ? null : value);
  };

  return (
    <div className="sample">
      <div className="sample__controls">
        {/* Play goes from the first sample, unless part-way through already. */}
        <button
          type="button"
          className="button button--small"
          disabled={evals.length < 2}
          data-no-explain="view"
          onClick={() => {
            if (playing) setPlaying(false);
            else {
              if (index >= last) setChosen(0);
              setPlaying(true);
            }
          }}
        >
          {playing ? "Stop playing" : "Play"}
        </button>
        <Explained id="runs.samples.evaluation">
          {control => <>
        <label className="visually-hidden" htmlFor={sliderId}>
          Sample at evaluation
        </label>
        <input
          {...control}
          id={sliderId}
          className="sample__slider"
          type="range"
          min={0}
          max={last}
          step={1}
          value={index}
          aria-valuetext={`Step ${row.step}, evaluation ${index + 1} of ${evals.length}`}
          onChange={(event) => choose(Number(event.target.value))}
        />
          </>}
        </Explained>
        <span className="sample__step" data-testid="sample-step">
          Step {formatCount(row.step)} <span className="sample__meta">· validation loss {formatLoss(row.val_loss)} · {index + 1} of {evals.length}</span>
        </span>
      </div>
      <pre className="sample__text" data-testid="sample-text">
        {row.sample}
      </pre>
      <p className="run-chart__note">
        The sample continues <code>{visiblePrompt(row.sample_settings?.prompt ?? prompt)}</code>.
        {row.sample_settings && ` The evaluation drew ${formatCount(row.sample_settings.max_new_tokens)} tokens at temperature ${row.sample_settings.temperature} with seed ${row.sample_settings.seed}.`}
      </p>
      <ReproduceThis name="saved_sample" request={{ run_id: row.run_id, step: row.step }} />
    </div>
  );
});
