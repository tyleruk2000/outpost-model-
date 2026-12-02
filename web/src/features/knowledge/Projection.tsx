import { useRef, useState } from "react";
import { number, short, Table } from "./Teaching";
import type { Candidate, Level, ProjectionEvidence } from "./types";

const width = 560;
const height = 295;
const inset = 22;
const pointsPerPage = 15;
const explanation = {
  too_few_valid_passages: "At least three usable passages are needed for a two-dimensional view.",
  zero_variance: "The usable passage vectors are identical.",
  rank_deficient: "The usable passage vectors vary along fewer than two independent directions.",
  numerical_failure: "The display coordinates could not be calculated.",
};

type Props = { projection?: ProjectionEvidence | undefined; candidates: Candidate[]; inspected: string | undefined;
  chosen: string[]; level: Level; onInspect: (id: string) => void };

export function Projection({ projection, candidates, inspected, chosen, level, onInspect }: Props) {
  const [page, setPage] = useState(0);
  const refs = useRef(new Map<string, SVGGElement>());
  if (!projection) return <p className="section__note">This saved search has no retained passage map. A new scratch encoder search can produce one.</p>;
  if (projection.unavailable_reason || !projection.points.length) return <div className="kb-stack">
    <h3>Passage vector map</h3>
    <p className="section__note">{projection.unavailable_reason ? explanation[projection.unavailable_reason] : "No projected passage coordinates were saved."}
      {" "}The saved ranks still use the full passage vectors.</p>
  </div>;
  const byId = new Map(candidates.map(candidate => [candidate.chunk_id, candidate]));
  const ranked = projection.points.map(point => ({ ...point, rank: byId.get(point.chunk_id)?.rank ?? null,
    score: byId.get(point.chunk_id)?.score ?? null })).sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity));
  const query = projection.query;
  const coordinates = query ? [...ranked, query] : ranked;
  const bounds = {
    minX: Math.min(0, ...coordinates.map(point => point.x)), maxX: Math.max(0, ...coordinates.map(point => point.x)),
    minY: Math.min(0, ...coordinates.map(point => point.y)), maxY: Math.max(0, ...coordinates.map(point => point.y)),
  };
  const scale = Math.min((width - inset * 2) / (bounds.maxX - bounds.minX || 1), (height - inset * 2) / (bounds.maxY - bounds.minY || 1));
  const screenX = (x: number) => width / 2 + (x - (bounds.minX + bounds.maxX) / 2) * scale;
  const screenY = (y: number) => height / 2 - (y - (bounds.minY + bounds.maxY) / 2) * scale;
  const selectedIndex = ranked.findIndex(point => point.chunk_id === inspected);
  const anchorIndex = Math.max(0, selectedIndex);
  const variance = projection.explained_variance_ratio;
  const [firstVariance, secondVariance] = variance ?? [null, null];
  const pct = (value: number | null) => value == null ? "unavailable" : value.toLocaleString("en-GB", { style: "percent", maximumFractionDigits: 2 });
  // Draw the selected point last so its outline stays visible when values overlap.
  const painterOrder = [...ranked.filter(point => point.chunk_id !== inspected), ...ranked.filter(point => point.chunk_id === inspected)];
  const go = (next: string) => {
    onInspect(next);
    const target = ranked.findIndex(item => item.chunk_id === next);
    setPage(Math.floor(Math.max(target, 0) / pointsPerPage));
  };
  return <figure className="kb-stack kb-projection">
    <figcaption><h3>Passage vector map</h3>
      <p className="section__note">Each dot is one saved passage vector. The diamond marks the question. This map uses two directions that capture variation among the passage vectors. The rank uses cosine similarity across all 32 coordinates.</p>
    </figcaption>
    <p className="section__note">Select a passage dot to see its source text, score and vector. Use the arrow keys to move between passage ranks.</p>
    <svg className="kb-projection-chart" viewBox={`0 0 ${width} ${height}`} role="group" aria-label="Passage vector map">
      <rect className="kb-map-track" width={width} height={height} rx={8} />
      <path className="kb-projection-axis" d={`M 0 ${screenY(0)} H ${width} M ${screenX(0)} 0 V ${height}`} />
      <text x={width - 8} y={height - 9} textAnchor="end">PCA 1</text>
      <text x={8} y={22}>PCA 2</text>
      {painterOrder.map(point => {
        const selected = point.chunk_id === inspected;
        const index = ranked.indexOf(point);
        return <g key={point.chunk_id} ref={node => { if (node) refs.current.set(point.chunk_id, node); else refs.current.delete(point.chunk_id); }}
          role="button" aria-label={point.rank === null ? `Passage ${short(point.chunk_id)} on the map` : `Passage at rank ${point.rank} on the map`}
          aria-pressed={selected} data-projection-x={point.x} data-projection-y={point.y} tabIndex={index === anchorIndex ? 0 : -1} className="kb-projection-point"
          transform={`translate(${screenX(point.x)}, ${screenY(point.y)})`} onClick={() => go(point.chunk_id)}
          onKeyDown={event => {
            if (event.key === "Enter" || event.key === " ") { event.preventDefault(); go(point.chunk_id); }
            const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 :
              event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
            if (step) {
              event.preventDefault();
              const next = ranked[(index + step + ranked.length) % ranked.length];
              if (next) { go(next.chunk_id); refs.current.get(next.chunk_id)?.focus(); }
            }
          }}>
          <title>{point.rank === null ? "Unranked passage" : `Rank ${point.rank}`}, PCA 1 {point.x}, PCA 2 {point.y}, cosine {number(point.score)}</title>
          <circle r="14" className="kb-projection-hit" />
          {(selected || chosen.includes(point.chunk_id)) && <circle r="9" className="kb-projection-ring" />}
          <circle r="5" className="kb-projection-dot" />
        </g>;
      })}
      {query && <g className="kb-projection-query" transform={`translate(${screenX(query.x)}, ${screenY(query.y)})`}
        role="img" aria-label="Question on the map" data-projection-x={query.x} data-projection-y={query.y}>
        <path d="M 0 -8 L 8 0 L 0 8 L -8 0 Z" />
        <text x={screenX(query.x) > width - 100 ? -11 : 11} y="-5" textAnchor={screenX(query.x) > width - 100 ? "end" : "start"}>Question</text>
      </g>}
    </svg>
    <p className="section__note">PCA 1 shows {pct(firstVariance)} of passage variation. PCA 2 shows {pct(secondVariance)}.
      {" "}Distances on the map can differ from full-vector similarity.
      {!query && " The question had no usable vector to show."}</p>
    {level !== "Beginner" && <div className="kb-stack">
      <Table label="Projected passage coordinates" headings={["Item", "PCA 1", "PCA 2", "32-coordinate cosine", "Supplied passages"]}>
        {query && <tr><th scope="row">Question</th><td>{query.x}</td><td>{query.y}</td><td>—</td><td>—</td></tr>}
        {ranked.slice(page * pointsPerPage, (page + 1) * pointsPerPage).map(point => <tr key={point.chunk_id} data-selected={point.chunk_id === inspected}>
          <th scope="row"><button type="button" className="button button--small" aria-pressed={point.chunk_id === inspected}
            onClick={() => go(point.chunk_id)}>Inspect mapped {point.rank === null ? short(point.chunk_id) : `rank ${point.rank}`}</button></th>
          <td>{point.x}</td><td>{point.y}</td><td>{number(point.score)}</td><td>{chosen.includes(point.chunk_id) ? "Selected" : "—"}</td>
        </tr>)}
      </Table>
      {ranked.length > pointsPerPage && <div className="kb-actions">
        <button className="button button--small" type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous mapped passages</button>
        <span>{page * pointsPerPage + 1}–{Math.min(ranked.length, (page + 1) * pointsPerPage)} of {ranked.length}</span>
        <button className="button button--small" type="button" disabled={(page + 1) * pointsPerPage >= ranked.length}
          onClick={() => setPage(page + 1)}>Next mapped passages</button>
      </div>}
    </div>}
  </figure>;
}
