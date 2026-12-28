/**
 * Section 7: with two or three runs, size against quality: each run's 32-bit file and its
 * loss on shared windows (the same windows for every run, at the shortest chosen context),
 * as a table and a scatter. Only the chosen run is timed.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { formatBytes, formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import type { Bench } from "./edgeApi";
import { msSpread, speed } from "./edgeMath";
import { figure } from "./VariantQuality";

const W = 480, H = 260, LEFT = 64, RIGHT = 16, TOP = 16, BOTTOM = 48;

/** "Chosen run" or "Run 2", and for a recorded bench the size its record names: "Chosen run, the Small GPT". */
export function runName(index: number, sizes?: (string | null)[]): string {
  const base = index === 0 ? "Chosen run" : `Run ${index + 1}`;
  const size = sizes?.[index];
  return size ? `${base}, the ${size} GPT` : base;
}

/** `sizes`: for a recorded bench, each run's size as its record names it. */
export function SizeAgainstQuality({ bench, sizes }: { bench: Bench; sizes?: (string | null)[] }) {
  const comparison = bench.size_comparison;
  if (!comparison) return <section className="edge-section" aria-labelledby="edge-size-heading">
    <h2 id="edge-size-heading">Size against quality</h2>
    <p role="status">This bench measured one run. Choose a second or third run on the same dataset and tokeniser before Start to compare sizes on shared windows.</p>
  </section>;
  const f32 = bench.variants.find(variant => variant.id === "f32");
  const timed = f32 ? speed(f32) : null;
  const points = comparison.runs.filter(run => run.file_bytes !== null && run.shared_windows_loss !== null) as
    { run_id: string; file_bytes: number; shared_windows_loss: number; parameters: number }[];
  const xs = points.map(point => point.file_bytes), ys = points.map(point => point.shared_windows_loss);
  const [x0, x1] = [0, Math.max(...xs, 1) * 1.1];
  const [y0, y1] = [Math.min(...ys) * 0.95, Math.max(...ys) * 1.05];
  const px = (value: number) => LEFT + ((value - x0) / (x1 - x0 || 1)) * (W - LEFT - RIGHT);
  const py = (value: number) => H - BOTTOM - ((value - y0) / (y1 - y0 || 1)) * (H - TOP - BOTTOM);
  const name = (index: number) => runName(index, sizes);
  const pointName = (index: number) => sizes?.[index] ? `${sizes[index]} GPT` : name(index);
  return <section className="edge-section" aria-labelledby="edge-size-heading">
    <h2 id="edge-size-heading">Size against quality</h2>
    <p>Losses measured on different <GlossaryTerm term="Context length">context lengths</GlossaryTerm> measure different things, so every run’s 32-bit model was also measured on the same {formatCount(comparison.windows.batches)} batches of {formatCount(comparison.windows.batch_size)} windows of {formatCount(comparison.windows.context)} tokens, from {comparison.windows.from}: {comparison.windows.label}. Each run’s own-window loss is beside it. Only the chosen run was timed.</p>
    <TableScroll label="Size against quality, by run">
      <table className="data-table teaching-table">
        <caption>Size against quality, by run (measured)</caption>
        <thead><tr><th scope="col">Run</th><th scope="col"><GlossaryTerm term="Parameter">Parameters</GlossaryTerm></th><th scope="col">32-bit file</th><th scope="col">Loss, shared windows</th><th scope="col">Loss, its own windows</th><th scope="col">First token, warm</th><th scope="col">Later tokens a second, warm</th></tr></thead>
        <tbody>{comparison.runs.map((run, index) => <tr key={run.run_id}>
          <th scope="row">{name(index)} ({run.run_id})</th>
          <td className="edge-figure">{formatCount(run.parameters)}</td>
          <td className="edge-figure">{run.file_bytes === null ? "—" : formatBytes(run.file_bytes)}</td>
          <td className="edge-figure">{run.shared_windows_loss === null ? "Not measured" : figure(run.shared_windows_loss)}</td>
          <td className="edge-figure">{run.own_windows_loss === null ? "Not measured" : figure(run.own_windows_loss)}</td>
          {index === 0 && timed?.warmFirstToken
            ? <><td className="edge-figure">{msSpread(timed.warmFirstToken)}</td><td className="edge-figure">{timed.laterTokensPerSecond ? msSpread(timed.laterTokensPerSecond, "tokens a second") : "—"}</td></>
            : <td colSpan={2}>Not timed: the bench times the chosen run only</td>}
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {points.length > 1 && <figure className="edge-scatter">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Scatter of each run's 32-bit file size against its loss on shared windows: ${points.map(point => `${formatBytes(point.file_bytes)}, loss ${figure(point.shared_windows_loss)}`).join("; ")}`}>
        <line className="edge-scatter__axis" x1={LEFT} y1={H - BOTTOM} x2={W - RIGHT} y2={H - BOTTOM} />
        <line className="edge-scatter__axis" x1={LEFT} y1={TOP} x2={LEFT} y2={H - BOTTOM} />
        <text x={(LEFT + W - RIGHT) / 2} y={H - 12} textAnchor="middle">32-bit file size (bytes), measured</text>
        <text x={14} y={(TOP + H - BOTTOM) / 2} textAnchor="middle" transform={`rotate(-90 14 ${(TOP + H - BOTTOM) / 2})`}>Loss on shared windows</text>
        <text x={LEFT} y={H - BOTTOM + 16} textAnchor="middle">0</text>
        <text x={W - RIGHT} y={H - BOTTOM + 16} textAnchor="end">{formatBytes(x1)}</text>
        <text x={LEFT - 6} y={TOP + 10} textAnchor="end">{y1.toFixed(3)}</text>
        <text x={LEFT - 6} y={H - BOTTOM} textAnchor="end">{y0.toFixed(3)}</text>
        {points.map(point => {
          const index = comparison.runs.findIndex(run => run.run_id === point.run_id);
          return <g key={point.run_id}>
            <circle className="edge-scatter__point" cx={px(point.file_bytes)} cy={py(point.shared_windows_loss)} r={6} />
            {/* A point in the right half is named to its left, so a long name ("Medium GPT") is not cut at the edge. */}
            {px(point.file_bytes) > (LEFT + W - RIGHT) / 2
              ? <text x={px(point.file_bytes) - 10} y={py(point.shared_windows_loss) - 8} textAnchor="end">{pointName(index)}</text>
              : <text x={px(point.file_bytes) + 10} y={py(point.shared_windows_loss) - 8}>{pointName(index)}</text>}
          </g>;
        })}
      </svg>
      <figcaption className="edge-caption">Each point is one run: its 32-bit file measured with stat, its loss measured by the bench on the shared windows. The table above holds the same figures.</figcaption>
    </figure>}
  </section>;
}
