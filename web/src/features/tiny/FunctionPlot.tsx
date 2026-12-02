import { useId } from "react";

// Normal CDF approximation for the drawn guide curve. The coloured point uses
// the captured native GELU output directly, independently of this approximation.
function normalCdf(x: number) {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const tail = Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI) * t *
    (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return x >= 0 ? 1 - tail : tail;
}
export function FunctionPlot({ kind, input, output }: {kind:"loss" | "gelu"; input:number; output:number}) {
  const id = useId(), loss = kind === "loss";
  if (!Number.isFinite(input) || !Number.isFinite(output) || (loss && (input <= 0 || input > 1))) return null;
  const left = loss ? Math.min(0.01,input) : Math.min(-3,input), right = loss ? 1 : Math.max(3,input);
  const curve = (x:number) => loss ? -Math.log(x) : x * normalCdf(x);
  const points = Array.from({length:121},(_,i) => {
    const x = left + (right-left)*i/120;
    return {x, y:curve(x)};
  });
  const bottom = Math.min(0,output,...points.map(p=>p.y)), top = Math.max(output,...points.map(p=>p.y));
  const px = (x:number) => 52 + 276*(x-left)/(right-left);
  const py = (y:number) => 111 - 94*(y-bottom)/(top-bottom || 1);
  return <figure className="tiny-function"><figcaption id={id}>{loss ? "Loss against the expected piece’s probability" : "GELU for the selected neuron"}</figcaption>
    <svg viewBox="0 0 350 145" role="img" aria-labelledby={id}>
      <path d="M 52 13 V 111 H 330" fill="none" stroke="var(--ink-2)"/>
      <polyline points={points.map(p=>`${px(p.x)},${py(p.y)}`).join(" ")} fill="none" stroke="var(--ink-2)" strokeWidth="2"/>
      <circle cx={px(input)} cy={py(output)} r="4" fill="var(--accent)"/>
      <g fill="var(--ink-2)" fontSize="10"><text x="48" y="20" textAnchor="end">{top.toPrecision(3)}</text>
        <text x="48" y="112" textAnchor="end">{bottom.toPrecision(3)}</text><text x="52" y="126">{left.toPrecision(2)}</text><text x="329" y="126" textAnchor="end">{right}</text>
        <text x="190" y="141" textAnchor="middle">{loss ? "Probability of expected ID" : "Before GELU"}</text></g>
    </svg>
    <p>The line shows {loss ? "the negative natural logarithm. Height is loss in nats" : "the approximate GELU function. Height is the transformed feature value"}.
      The dot uses the actual recorded pair ({input}, {output}).</p>
  </figure>;
}
