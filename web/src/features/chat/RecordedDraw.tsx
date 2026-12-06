import type { GenStep } from "../../api/types";
import { formatProbability } from "../../components/format";
import { spokenText } from "../../components/TokenStrip";

function Probability({ label, value }: { label: string; value: number }) {
  return <div className="reply-path__probability">
    <span>{label}</span><span className="reply-path__track" aria-hidden="true">
      <i style={{ width: `${100 * value}%` }} />
    </span><strong>{formatProbability(value)}</strong>
  </div>;
}

export function RecordedDraw({ step, showChances = true, explainOrder = true }: { step: GenStep; showChances?: boolean; explainOrder?: boolean }) {
  const draw = step.sampling_evidence;
  if (!draw) return <p>The original server did not record the random point or this token’s full score.</p>;
  const validPoint = Number.isFinite(draw.point) && Number.isFinite(draw.lower) && Number.isFinite(draw.upper)
    && draw.lower <= draw.point && draw.point < draw.upper;
  const end = validPoint ? Math.max(1, draw.upper) : 1;
  const percent = (value: number) => `${100 * value / end}%`;
  return <div className="reply-path__charts">
    {showChances && <figure><figcaption>Chance of {spokenText(step.token.text)} (ID {step.token.id})</figcaption>
      {Number.isFinite(draw.base_prob) && <Probability label="Before settings" value={draw.base_prob} />}
      {Number.isFinite(draw.prob) && <Probability label="After settings" value={draw.prob} />}
    </figure>}
    <figure><figcaption>Where the random point landed</figcaption>
      {validPoint ? <>{explainOrder && <p>The sampler lines up the tokens by id. A larger chance takes up more space.</p>}
      <div className="reply-path__ruler" aria-hidden="true">
        <span style={{ left: percent(draw.lower), width: percent(draw.upper - draw.lower) }} />
        <i style={{ left: percent(draw.point) }} />
      </div>
      <div className="reply-path__ends"><span>0</span><span>{end}</span></div>
      <p>Point <strong>{draw.point.toPrecision(4)}</strong> landed on the token with ID <strong>{draw.sampled_id}</strong>.
        {draw.forced && <> A forced choice then replaced it with id {step.token.id}.</>}</p>
      <details><summary>Exact point and interval</summary>
        <p><code>{draw.lower} ≤ {draw.point} &lt; {draw.upper}</code></p>
      </details></> : <p>The random point and its interval are unavailable for this decision.</p>}
    </figure>
  </div>;
}
