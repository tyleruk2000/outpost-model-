/**
 * AdamW's update of one weight, written out line by line with every number labelled,
 * so it can be checked with a calculator: each line's result is worked out from the
 * rounded numbers written on it (see `oneStep.ts` `updateLines`). The model's own new
 * value, as the step left it, is shown underneath to compare.
 */

import { Fragment, useId } from "react";
import type { OneStepResult } from "../../api/types";
import { agreement, FIGURES, type SumLine, updateLines, written } from "./oneStepHelpers";

/** `text` with a line-break opportunity after each ".", so `blocks.1.ln_2.bias` wraps between its parts, not inside a word. */
function BreakAtDots({ text }: { text: string }) {
  const pieces = text.split(".");
  return (
    <>
      {pieces.map((piece, index) => (
        <Fragment key={index}>
          {piece}
          {index < pieces.length - 1 ? (
            <>
              .<wbr />
            </>
          ) : null}
        </Fragment>
      ))}
    </>
  );
}

/**
 * One written-out sum: its title, its rule in symbols, then the numbers, each with
 * what it is under it (and, for a screen reader, before it: "β1, 0.9"). Every sum the
 * One step page shows is drawn by this, from a `SumLine` (`oneStep.ts`).
 */
export function SumLineView({ line }: { line: SumLine }) {
  const titleId = useId();
  return (
    <li className="sum" aria-labelledby={titleId}>
      <h4 className="sum__title" id={titleId}>
        {line.title}
      </h4>
      <p className="sum__rule">{line.rule}</p>
      <p className="sum__numbers">
        {line.parts.map((part, index) =>
          typeof part === "string" ? (
            <span key={index} className="sum__sign">
              {part}
            </span>
          ) : (
            <span key={index} className="sum__number">
              <span className="visually-hidden">{part.label}, </span>
              <span className="sum__value">{written(part.value)}</span>
              <span className="sum__label" aria-hidden="true">
                <BreakAtDots text={part.label} />
              </span>
            </span>
          ),
        )}
        <span className="sum__sign"> = </span>
        <span className="sum__number sum__number--result">
          <span className="visually-hidden">{line.title}, </span>
          <span className="sum__value">{written(line.result)}</span>
          <span className="sum__label" aria-hidden="true">
            {line.title.toLowerCase()}
          </span>
        </span>
      </p>
    </li>
  );
}

export interface UpdateArithmeticProps {
  result: OneStepResult;
  /** How the learning rate was worked out for this step, when the run's settings say. */
  learningRate: SumLine | null;
}

export function UpdateArithmetic({ result, learningRate }: UpdateArithmeticProps) {
  const { update, backward } = result;
  const lines = updateLines(update, backward);
  const last = lines[lines.length - 1];
  const compared = last ? agreement(last.result, update.new_value) : null;
  return (
    <div className="update-arithmetic">
      <ol className="update-arithmetic__lines" aria-label={`The update of ${update.parameter}[${update.index.join(", ")}], line by line`}>
        {learningRate ? <SumLineView line={learningRate} /> : null}
        {lines.map((line) => (
          <SumLineView key={line.id} line={line} />
        ))}
      </ol>
      <p className="update-arithmetic__check">
        The model's own new value for this weight, read back after the step: <span className="num">{written(update.new_value)}</span>.{" "}
        {compared?.kind === "same"
          ? `The sums above give the same, to the ${FIGURES} figures shown.`
          : compared?.kind === "last_figure"
            ? "The sums above, worked from rounded numbers, differ from it in the last figure: the rounding, not a different sum."
            : `The sums above differ from it slightly, by ${written(compared?.difference ?? 0)}: each line's rounding carries into the next, and the model works in 32-bit floating point.`}
      </p>
    </div>
  );
}
