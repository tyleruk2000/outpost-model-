import { useId } from "react";
import { count, decision, inStepOrder, kindName, size, type Preview, type SavedFile } from "./retention";

const COLUMN = 56;
const BAR = 28;
const PLOT = 120;
const TOP = 8;
const LABELS = 34;

/**
 * One column per saved file of the run, in step order. Each bar is as tall as that
 * file's size, compared with the largest one. A filled bar is kept; an empty, dashed
 * outline would be removed. Full checkpoints and snapshots have their own colour,
 * and the word under each bar says keep or remove, so colour never carries it alone.
 */
export function SavedStepsPicture({ preview }: { preview: Preview }) {
  const titleId = useId();
  const files = inStepOrder(preview.entries);
  if (files.length === 0) return null;
  const largest = Math.max(1, ...files.map(file => file.bytes ?? 0));
  const width = files.length * COLUMN + 8;
  const height = TOP + PLOT + LABELS;
  const removing = files.filter(file => file.would_remove).length;
  const summary = files.map(file => `${kindName(file.format)} at step ${count(file.step)}, ${file.bytes == null ? "size unknown" : size(file.bytes)}, ${decision(file).word.toLowerCase()}`).join("; ");

  return <figure className="saved-steps" aria-labelledby={titleId}>
    <h5 id={titleId} className="saved-steps__title">The run’s saved steps{removing > 0 ? `: ${count(removing)} would be removed` : ": all kept"}</h5>
    <div className="saved-steps__scroll">
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
        aria-label={`Saved files in step order: ${summary}.`}>
        <line className="saved-steps__axis" x1={0} x2={width} y1={TOP + PLOT} y2={TOP + PLOT} />
        {files.map((file, index) => <SavedBar key={`${file.format}-${file.step}`} file={file} index={index} largest={largest} />)}
      </svg>
    </div>
    <figcaption>
      <ul className="saved-steps__legend">
        <li><span aria-hidden="true" className="saved-steps__swatch saved-steps__swatch--checkpoint" />Full checkpoint, kept</li>
        <li><span aria-hidden="true" className="saved-steps__swatch saved-steps__swatch--snapshot" />Snapshot, kept</li>
        <li><span aria-hidden="true" className="saved-steps__swatch saved-steps__swatch--remove" />Would be removed (dashed outline)</li>
      </ul>
      <p className="section__note">Each bar is one saved file, as tall as its size beside the largest ({size(largest)}). The number under it is the training step it was saved at. A bar with no size known is drawn as a short grey stub.</p>
    </figcaption>
  </figure>;
}

function SavedBar({ file, index, largest }: { file: SavedFile; index: number; largest: number }) {
  const x = index * COLUMN + (COLUMN - BAR) / 2 + 4;
  const known = file.bytes != null;
  const tall = known ? Math.max(3, (file.bytes! / largest) * PLOT) : 6;
  const y = TOP + PLOT - tall;
  const tone = !known ? "unknown" : file.would_remove ? `remove saved-steps__bar--${file.format}` : file.format;
  return <g>
    <rect className={`saved-steps__bar saved-steps__bar--${tone}`} x={x} y={y} width={BAR} height={tall} rx={2} />
    <text className="saved-steps__step" x={x + BAR / 2} y={TOP + PLOT + 14} textAnchor="middle">{count(file.step)}</text>
    <text className={`saved-steps__word${file.would_remove ? " saved-steps__word--remove" : ""}`} x={x + BAR / 2} y={TOP + PLOT + 28} textAnchor="middle">
      {file.would_remove ? "remove" : "keep"}
    </text>
  </g>;
}

/**
 * The kept bytes against the limit: a filled part for what stays, a dashed part for
 * what would go, and a mark at the limit itself.
 */
export function LimitMeter({ preview }: { preview: Preview }) {
  const policy = preview.preview_policy;
  const kept = preview.totals.retained.exact_bytes;
  const gone = preview.totals.removable.exact_bytes;
  if (policy.mode !== "limit_bytes" || kept == null || gone == null) return null;
  const scale = Math.max(1, kept + gone, policy.limit_bytes);
  const WIDTH = 1000;
  const keptWidth = (kept / scale) * WIDTH;
  const goneWidth = (gone / scale) * WIDTH;
  const limitX = Math.min(WIDTH - 2, (policy.limit_bytes / scale) * WIDTH);
  return <figure className="limit-meter">
    <svg viewBox={`0 0 ${WIDTH} 24`} preserveAspectRatio="none" role="img"
      aria-label={`${size(kept)} kept and ${size(gone)} removed, against a limit of ${size(policy.limit_bytes)}.`}>
      <rect className="limit-meter__track" x={0} y={0} width={WIDTH} height={24} />
      <rect className="limit-meter__kept" x={0} y={0} width={keptWidth} height={24} />
      {goneWidth > 0 && <rect className="limit-meter__gone" x={keptWidth} y={1} width={Math.max(0, goneWidth - 1)} height={22} />}
      <rect className="limit-meter__limit" x={limitX} y={0} width={2} height={24} />
    </svg>
    <figcaption className="section__note">Filled: {size(kept)} kept. Dashed: {size(gone)} would be removed. The upright mark is the limit, {size(policy.limit_bytes)}.
      {preview.protected_excess_bytes != null && preview.protected_excess_bytes > 0 &&
        ` The files that must be kept already go ${size(preview.protected_excess_bytes)} over it, so the limit cannot be met.`}</figcaption>
  </figure>;
}
