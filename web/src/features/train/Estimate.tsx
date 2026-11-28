/** What the settings will train: the model's size and a rough guess at how long it takes. */

import type { Device } from "../../api/types";
import { formatCount } from "../../components/format";
import { estimateTrainingSeconds, formatDuration, parameterCount, type TrainingShape } from "./estimate";

export interface EstimateProps {
  /** The shape and run length, or null while a setting it needs is not a valid number. */
  shape: Omit<TrainingShape, "vocab_size"> | null;
  /** The chosen tokeniser's vocabulary size, if one is chosen. */
  vocabSize: number | null;
  device: Device;
  /** Why "auto" chose `device`, when the device is "auto". */
  autoNote?: string | null;
}

export function Estimate({ shape, vocabSize, device, autoNote = null }: EstimateProps) {
  let body;
  if (!shape) body = <p className="estimate__note">Correct the settings marked to see an estimate.</p>;
  else if (vocabSize === null) body = <p className="estimate__note">Choose a tokeniser to see an estimate: its vocabulary sets the embedding's size.</p>;
  else {
    const full = { ...shape, vocab_size: vocabSize };
    const tokensPerStep = shape.batch_size * shape.block_size;
    body = (
      <>
        <p className="estimate__number">
          <span className="num">{formatCount(parameterCount(full))}</span> parameters
        </p>
        <p className="estimate__line">
          {shape.n_layer} {shape.n_layer === 1 ? "layer" : "layers"} of width {shape.n_embd}, a vocabulary of {formatCount(vocabSize)} tokens,
          reading up to {formatCount(shape.block_size)} tokens at once.
        </p>
        <p className="estimate__line">
          Each step learns from {formatCount(shape.batch_size)} × {formatCount(shape.block_size)} = {formatCount(tokensPerStep)} tokens;{" "}
          {formatCount(shape.steps)} steps see {formatCount(tokensPerStep * shape.steps)} in all.
        </p>
        <p className="estimate__line">
          Training takes <strong>{formatDuration(estimateTrainingSeconds(full, device))}</strong> on the {device}, as a rough guess from the
          model's size. The run shows its real speed in tokens per second.
        </p>
        {autoNote ? <p className="estimate__line">{autoNote}</p> : null}
      </>
    );
  }
  return (
    <section className="estimate" data-testid="estimate" aria-label="What this will train">
      <h2 className="estimate__title">What this will train</h2>
      {body}
    </section>
  );
}
