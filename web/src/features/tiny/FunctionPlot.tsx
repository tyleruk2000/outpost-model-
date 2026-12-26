import { useId } from "react";
import { useWidth } from "../../components/useWidth";

// Normal CDF approximation for the drawn guide curve. The coloured point uses
// the captured native GELU output directly, independently of this approximation.
function normalCdf(x: number) {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const tail = Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI) * t *
    (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return x >= 0 ? 1 - tail : tail;
}
/**
 * Drawn at its frame's width (`WIDTH` until measured) rather than scaled from a viewBox,
 * so its text stays at the chart tick size whatever the column.
 */
const WIDTH = 350, HEIGHT = 145, LEFT = 52, RIGHT = 20;

export function FunctionPlot({ kind, input, output }: {kind:"loss" | "gelu"; input:number; output:number}) {
  const id = useId(), loss = kind === "loss";
  const [frameRef, width] = useWidth(WIDTH);
  if (!Number.isFinite(input) || !Number.isFinite(output) || (loss && (input <= 0 || input > 1))) return null;
  const left = loss ? Math.min(0.01,input) : Math.min(-3,input), right = loss ? 1 : Math.max(3,input);
  const curve = (x:number) => loss ? -Math.log(x) : x * normalCdf(x);
  const points = Array.from({length:121},(_,i) => {
    const x = left + (right-left)*i/120;
    return {x, y:curve(x)};
  });
  const bottom = Math.min(0,output,...points.map(p=>p.y)), top = Math.max(output,...points.map(p=>p.y));
  const end = width - RIGHT;
  const px = (x:number) => LEFT + (end-LEFT)*(x-left)/(right-left);
  const py = (y:number) => 111 - 94*(y-bottom)/(top-bottom || 1);
  return <figure className="tiny-function"><figcaption id={id}>{loss ? "Loss against the expected token’s probability" : "GELU for the selected neuron"}</figcaption>
    <div className="tiny-function__plot" ref={frameRef}><svg width={width} height={HEIGHT} role="img" aria-labelledby={id}>
      <path className="tiny-function__axis" d={`M ${LEFT} 13 V 111 H ${end}`}/>
      <polyline className="tiny-function__line" points={points.map(p=>`${px(p.x)},${py(p.y)}`).join(" ")}/>
      <circle className="tiny-function__point" cx={px(input)} cy={py(output)} r="4"/>
      <g className="tiny-function__tick"><text x="48" y="20" textAnchor="end">{top.toPrecision(3)}</text>
        <text x="48" y="112" textAnchor="end">{bottom.toPrecision(3)}</text><text x={LEFT} y="126">{left.toPrecision(2)}</text><text x={end-1} y="126" textAnchor="end">{right}</text></g>
      <text className="tiny-function__label" x={(LEFT+end)/2} y="141" textAnchor="middle">{loss ? "Probability of expected ID" : "Before GELU"}</text>
    </svg></div>
    <p>The line shows {loss ? "the negative natural logarithm. Height is loss in nats" : "the approximate GELU function. Height is the transformed feature value"}.
      The dot uses the actual recorded pair ({input}, {output}).</p>
  </figure>;
}
