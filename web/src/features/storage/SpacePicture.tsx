import { useId } from "react";
import type { RunInfo, StorageItem, StorageRest } from "../../api/types";
import { formatBytes } from "../../components/format";
import { useRecordNames } from "../../components/recordNames";
import { formatShare, spaceShares } from "./space";

const WIDTH = 1000;
const GAP = 3;

/** One bar of the recorded sizes, each block as wide as its share, with the same figures written out below. */
export function SpacePicture({ items, runs, rest = [] }: { items: StorageItem[]; runs: RunInfo[] | undefined; rest?: StorageRest[] }) {
  const titleId = useId();
  const names = useRecordNames();
  const { parts, total, runBytes, unmeasured } = spaceShares(items, runs, rest, names);
  if (parts.length === 0) return null;
  const summary = parts.map((part) => `${part.label} ${formatBytes(part.bytes)}, ${formatShare(part.bytes, total)}`).join("; ");
  let x = 0;
  let runIndex = 0;
  const blocks = parts.map((part) => {
    const width = total > 0 ? (part.bytes / total) * WIDTH : 0;
    const start = x;
    x += width;
    const tone = part.kind === "run" ? (runIndex++ % 2 === 0 ? "a" : "b") : "a";
    const drawn = Math.max(0, width - GAP);
    const archived = part.bytes > 0 ? (part.archived / part.bytes) * drawn : 0;
    return { part, tone, start, drawn, archived };
  });
  const anyArchived = parts.some((part) => part.archived > 0);

  return <section className="section storage-card" aria-labelledby={titleId}>
    <figure className="space-figure" aria-labelledby={titleId}>
      <h2 className="section__title" id={titleId}>Where the space goes</h2>
      {runBytes > 0 && <p>Runs hold <strong className="num">{formatShare(runBytes, total)}</strong> of the <span className="num">{formatBytes(total)}</span> the lab has recorded.</p>}
      <svg className="space-bar" viewBox={`0 0 ${WIDTH} 32`} preserveAspectRatio="none" role="img" aria-label={`Recorded sizes, largest first: ${summary}.`}>
        <rect className="space-bar__track" x={0} y={0} width={WIDTH} height={32} />
        {blocks.map(({ part, tone, start, drawn, archived }) => <g key={part.key}>
          <rect data-part={part.key} className={`space-part space-part--${part.kind} space-part--${tone}`} x={start} y={0} width={drawn} height={32}>
            <title>{`${part.label}: ${formatBytes(part.bytes)}`}</title>
          </rect>
          {archived > 0 && <rect className="space-part__archive" x={start + drawn - archived} y={0} width={archived} height={32} />}
        </g>)}
      </svg>
      <figcaption className="visually-hidden">Each block is one run, all the items of one other kind, or the other files of one folder in the data folder, as wide as its share of the recorded total.</figcaption>
      <ul className="space-legend">
        {blocks.map(({ part, tone }) => <li key={part.key}>
          <span aria-hidden="true" className={`space-swatch space-part--${part.kind} space-part--${tone}`} />
          <span className="space-legend__label">{part.label}</span>
          <span className="num space-legend__size">{formatBytes(part.bytes)} · {formatShare(part.bytes, total)}{part.archived > 0 && ` · ${formatBytes(part.archived)} of it in the archive`}</span>
          {part.saveCopies !== undefined && <span className="space-legend__note">
            {formatBytes(part.saveCopies)} of it are copies of chat training saves: each run keeps its own copy as well.
            Deleting a run leaves these. Only Delete lab data, in Settings, removes them.
          </span>}
        </li>)}
      </ul>
      <p className="section__note">
        Sizes as the lab records them. A run’s size includes saved steps kept in the archive or in another storage location.
        {rest.length > 0 && " Every other file in the lab’s data folder is counted once, by the folder it is in: the saved records listed under Other saved records, saved N-gram lab models, settings and the rest."}
        {anyArchived && " The paler end of a block is the part in the archive."}
        {unmeasured > 0 && ` ${unmeasured} ${unmeasured === 1 ? "item" : "items"} could not be measured and ${unmeasured === 1 ? "is" : "are"} left out.`}
      </p>
    </figure>
  </section>;
}
