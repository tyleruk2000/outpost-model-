/**
 * A small plain-SVG plot of one mathematical function with one measured point on it:
 * the GELU curve with a real neuron's input and output, or the loss curve −ln p with
 * a real prediction's chance and loss. The point comes from the caller's measured
 * values; the curve is drawn from the same formula the server uses.
 */

import "./FunctionCurve.css";

const WIDTH = 260, HEIGHT = 170, LEFT = 36, RIGHT = 10, TOP = 10, BOTTOM = 34;

export interface FunctionCurveProps {
  /** The function drawn as the curve. */
  fn: (x: number) => number;
  domain: [number, number];
  /** The measured point: its x and y as returned by the calculation. */
  point: { x: number; y: number };
  xLabel: string;
  yLabel: string;
  /** The picture's text alternative: what it shows, with the point's values. */
  description: string;
  xTicks: number[];
  yTicks: number[];
  format?: (value: number) => string;
}

export function FunctionCurve({ fn, domain, point, xLabel, yLabel, description, xTicks, yTicks, format = String }: FunctionCurveProps) {
  const [x0, x1] = domain;
  const samples = Array.from({ length: 121 }, (_, i) => x0 + (x1 - x0) * i / 120);
  const values = samples.map(fn).filter(Number.isFinite);
  const y0 = Math.min(0, ...values, point.y, ...yTicks), y1 = Math.max(...values, point.y, ...yTicks);
  const sx = (x: number) => LEFT + (x - x0) / (x1 - x0) * (WIDTH - LEFT - RIGHT);
  const sy = (y: number) => TOP + (y1 - y) / ((y1 - y0) || 1) * (HEIGHT - TOP - BOTTOM);
  const path = samples.map((x, i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(fn(x)).toFixed(1)}`).join("");
  return <svg className="function-curve" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={description}>
    <title>{description}</title>
    {yTicks.map(tick => <g key={`y${tick}`}>
      <line className="function-curve__grid" x1={LEFT} x2={WIDTH - RIGHT} y1={sy(tick)} y2={sy(tick)} />
      <text className="function-curve__tick" x={LEFT - 4} y={sy(tick)} dy="0.32em" textAnchor="end">{format(tick)}</text>
    </g>)}
    {xTicks.map(tick => <text key={`x${tick}`} className="function-curve__tick" x={sx(tick)} y={HEIGHT - BOTTOM + 12} textAnchor="middle">{format(tick)}</text>)}
    {x0 < 0 && x1 > 0 && <line className="function-curve__axis" x1={sx(0)} x2={sx(0)} y1={TOP} y2={HEIGHT - BOTTOM} />}
    <line className="function-curve__axis" x1={LEFT} x2={WIDTH - RIGHT} y1={sy(Math.max(y0, 0))} y2={sy(Math.max(y0, 0))} />
    <path className="function-curve__line" d={path} />
    <line className="function-curve__guide" x1={sx(point.x)} x2={sx(point.x)} y1={sy(point.y)} y2={sy(Math.max(y0, 0))} />
    <line className="function-curve__guide" x1={LEFT} x2={sx(point.x)} y1={sy(point.y)} y2={sy(point.y)} />
    <circle className="function-curve__point" cx={sx(point.x)} cy={sy(point.y)} r="4" />
    <text className="function-curve__label" x={(LEFT + WIDTH - RIGHT) / 2} y={HEIGHT - 4} textAnchor="middle">{xLabel}</text>
    <text className="function-curve__label" x={LEFT + 4} y={TOP} dy="0.7em">{yLabel}</text>
  </svg>;
}
