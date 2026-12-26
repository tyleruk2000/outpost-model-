import { Link } from "react-router";
import { formatProbability } from "../../components/format";
import { guideHref } from "../../content/guideSlugs";
import { FunctionCurve } from "../../components/FunctionCurve";
import { pieceDisplay } from "./PredictionReadout";
import type { Lesson } from "./session";

function short(value: number) {
  return Number(value.toPrecision(4)).toString();
}

/**
 * The loss for the followed position, worked from the evaluation prediction already
 * calculated: training's cross-entropy at one position is −ln(chance of the target)
 * (`server/modellab/model/gpt.py`, `F.cross_entropy` on the raw scores).
 */
export function LossFromPrediction({ lesson, canCapture = true }: { lesson: Lesson; canCapture?: boolean }) {
  const evidence = lesson.prompt?.primary.evidence;
  const row = lesson.targets.rows[lesson.row]!;
  const target = row.targets[lesson.position];
  const chance = evidence?.kind === "prediction" && target !== undefined ? evidence.probabilities[target] : undefined;
  if (chance === undefined || !(chance > 0)) return <p>Calculate this prediction to see the loss for this one position worked out from its chance.{canCapture && " Capture one isolated update to see the loss training itself recorded."}</p>;
  const loss = -Math.log(chance);
  const answer = row.pieces[lesson.position + 1];
  const low = Math.min(0.01, chance / 2);
  return <div className="follow-loss-worked">
    <FunctionCurve fn={p => -Math.log(p)} domain={[low, 1]} point={{ x: chance, y: loss }}
      xLabel="Chance given to the right answer" yLabel="Loss (nats)" xTicks={[0, 0.5, 1]} yTicks={[Math.ceil(Math.max(loss, -Math.log(low)))]}
      description={`The loss curve, minus the natural log of the chance. This position's point is at chance ${formatProbability(chance)} and loss ${short(loss)} nats.`} />
    <div>
      <p><strong>Loss for this position: {short(loss)} <Link to={guideHref("docs/glossary.md", "nat-nats")}>nats</Link>.</strong>{" "}
        The right answer here is {answer ? <code>{pieceDisplay(answer)}</code> : `ID ${target}`} (ID {target}), the next token of the training text. The prediction gave it {formatProbability(chance)}.</p>
      <p><code>loss = −ln(chance) = −ln({short(chance)}) = {short(loss)}</code></p>
      <p>The curve shows why: a chance near 100% costs almost nothing, and the cost climbs steeply as the chance falls towards zero. Training lowers the average of this number over every position in a batch. This is <Link to={guideHref("docs/glossary.md", "cross-entropy")}>cross-entropy</Link>.</p>
      <p className="field__help">Worked from the evaluation prediction above, with dropout off. The loss a training update records for the same position can differ if the run uses dropout.</p>
    </div>
  </div>;
}
