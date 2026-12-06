import { niceTicks } from "../../components/chart";
import { figure } from "./api";

export interface Dot { x: number; y: number; series: number; hollow?: boolean; label?: string; large?: boolean }

const W = 420, H = 300, PAD = { left: 52, right: 12, top: 12, bottom: 40 };

/**
 * A plain SVG scatter plot. Each dot takes its series colour (`--series-N`, in fixed
 * order); a large dot with a label marks something special (a cluster centre). A
 * diagonal can be drawn where y = x. `summary` is the text alternative.
 */
export function Scatter({ dots, xLabel, yLabel, summary, diagonal = false, hideAxes = false }: {
  dots: Dot[]; xLabel: string; yLabel: string; summary: string; diagonal?: boolean; hideAxes?: boolean;
}) {
  const xs = dots.map(d => d.x), ys = dots.map(d => d.y);
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)], [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (diagonal) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1); }
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const px = (v: number) => PAD.left + (v - x0) / (x1 - x0) * (W - PAD.left - PAD.right);
  const py = (v: number) => H - PAD.bottom - (v - y0) / (y1 - y0) * (H - PAD.top - PAD.bottom);
  return <figure className="classic-scatter">
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={summary} className="classic-scatter__svg">
      {!hideAxes && <>
        {niceTicks(x0, x1, 4).map(t => <g key={"x" + t}><line x1={px(t)} x2={px(t)} y1={PAD.top} y2={H - PAD.bottom} className="chart__grid" />
          <text x={px(t)} y={H - PAD.bottom + 14} textAnchor="middle" className="classic-scatter__tick">{figure(t, 3)}</text></g>)}
        {niceTicks(y0, y1, 4).map(t => <g key={"y" + t}><line x1={PAD.left} x2={W - PAD.right} y1={py(t)} y2={py(t)} className="chart__grid" />
          <text x={PAD.left - 4} y={py(t) + 4} textAnchor="end" className="classic-scatter__tick">{figure(t, 3)}</text></g>)}
      </>}
      <text x={(PAD.left + W - PAD.right) / 2} y={H - 6} textAnchor="middle" className="classic-scatter__label">{xLabel}</text>
      <text x={12} y={(PAD.top + H - PAD.bottom) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(PAD.top + H - PAD.bottom) / 2})`} className="classic-scatter__label">{yLabel}</text>
      {diagonal && <line x1={px(x0)} y1={py(y0)} x2={px(x1)} y2={py(y1)} className="classic-scatter__diagonal" />}
      {dots.filter(d => !d.large).map((d, i) => <circle key={i} cx={px(d.x)} cy={py(d.y)} r={d.hollow ? 5 : 3.5}
        className={d.hollow ? "classic-scatter__dot classic-scatter__dot--hollow" : "classic-scatter__dot"} style={{ ["--dot" as string]: `var(--series-${d.series})` }}><title>{d.label}</title></circle>)}
      {dots.filter(d => d.large).map((d, i) => <g key={"c" + i}>
        <circle cx={px(d.x)} cy={py(d.y)} r={9} className="classic-scatter__centre" style={{ ["--dot" as string]: `var(--series-${d.series})` }} />
        <text x={px(d.x)} y={py(d.y) + 4} textAnchor="middle" className="classic-scatter__centre-label">{d.label}</text>
      </g>)}
    </svg>
  </figure>;
}
