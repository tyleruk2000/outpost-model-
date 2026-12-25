import { Explained } from "../../components/ControlHelp";
import { formatPercent } from "../../components/format";
import { VisualReading } from "../../components/VisualReading";
import { useRef, useState } from "react";
import { number, short, Table } from "./Teaching";
import type { Candidate, Level, ProjectionEvidence, ProjectionSpace } from "./types";

const width = 560;
const height = 295;
const inset = 22;
const pointsPerPage = 15;
const initialAzimuth = 30;
const initialElevation = 20;
const explanation = {
  too_few_valid_passages: "At least three usable passages are needed for a two-dimensional view.",
  zero_variance: "The usable passage vectors are identical.",
  rank_deficient: "The usable passage vectors vary along fewer than two independent directions.",
  numerical_failure: "The display coordinates could not be calculated.",
};
type Point = { x: number; y: number; z?: number | undefined };
type Props = { projection?: ProjectionEvidence | undefined; space?: ProjectionSpace | undefined;
  candidates: Candidate[]; inspected: string | undefined; chosen: string[]; level: Level; onInspect: (id: string) => void };

function rotate({ x, y, z = 0 }: Point, azimuth: number, elevation: number): Point {
  const horizontal = x * Math.cos(azimuth) + z * Math.sin(azimuth);
  const away = z * Math.cos(azimuth) - x * Math.sin(azimuth);
  return { x: horizontal, y: y * Math.cos(elevation) - away * Math.sin(elevation),
    z: y * Math.sin(elevation) + away * Math.cos(elevation) };
}

const spatialPoint = (values: number[]): Point => ({ x: values[0]!, y: values[1]!, z: values[2]! });
const pct = (value: number | null) => value == null ? "unavailable" : formatPercent(value, { digits: 2 });

export function Projection({ projection, space, candidates, inspected, chosen, level, onInspect }: Props) {
  const [page, setPage] = useState(0);
  const [mode, setMode] = useState<"2D" | "3D">("2D");
  const [azimuth, setAzimuth] = useState(initialAzimuth);
  const [elevation, setElevation] = useState(initialElevation);
  const [zoom, setZoom] = useState(100);
  const refs = useRef(new Map<string, SVGGElement>());
  if (!projection) return <p className="section__note">This saved search has no retained passage map. Run a new vector search to produce one.</p>;
  if (projection.unavailable_reason || !projection.points.length) return <div className="kb-stack">
    <h3>Passage vector map</h3>
    <p className="section__note">{projection.unavailable_reason ? explanation[projection.unavailable_reason] : "No projected passage coordinates were saved."}
      {" "}The saved ranks still use the full passage vectors.</p>
    {space?.available_axes === 1 && <details className="kb-details">
      <summary>Available first-axis coordinates</summary>
      <p className="section__note">PCA 1 shows {pct(space.explained_variance_ratio[0] ?? null)} of passage variation.</p>
      <Table label="Available first-axis coordinates" headings={["Item", "PCA 1"]}>
        {space.query && <tr><th scope="row">Question</th><td>{space.query.coordinates[0]}</td></tr>}
        {space.points.slice(page * pointsPerPage, (page + 1) * pointsPerPage).map(point =>
          <tr key={point.chunk_id}><th scope="row"><button type="button" className="button button--small" data-no-explain="selection"
            onClick={() => onInspect(point.chunk_id)}>Inspect {short(point.chunk_id)}</button></th><td>{point.coordinates[0]}</td></tr>)}
      </Table>
      <Pages page={page} total={space.points.length} onPage={setPage} />
    </details>}
  </div>;
  const has3D = space?.available_axes === 3;
  const in3D = mode === "3D" && has3D;
  const points: (Point & { chunk_id: string })[] = in3D ? space.points.map(point => ({ chunk_id: point.chunk_id, ...spatialPoint(point.coordinates) })) : projection.points;
  const query: Point | null = in3D ? (space.query && spatialPoint(space.query.coordinates)) : projection.query;
  const byId = new Map(candidates.map(candidate => [candidate.chunk_id, candidate]));
  const ranked = points.map(point => ({ ...point, rank: byId.get(point.chunk_id)?.rank ?? null,
    score: byId.get(point.chunk_id)?.score ?? null })).sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity));
  const selectedIndex = ranked.findIndex(point => point.chunk_id === inspected);
  const anchorIndex = Math.max(0, selectedIndex);
  const coordinates = query ? [...ranked, query] : ranked;
  const bounds = {
    minX: Math.min(0, ...coordinates.map(point => point.x)), maxX: Math.max(0, ...coordinates.map(point => point.x)),
    minY: Math.min(0, ...coordinates.map(point => point.y)), maxY: Math.max(0, ...coordinates.map(point => point.y)),
  };
  const radius = Math.max(0.01, ...coordinates.map((point: Point) => Math.hypot(point.x, point.y, point.z ?? 0)));
  const scale = in3D ? (height / 2 - inset) / radius * (zoom / 100)
    : Math.min((width - inset * 2) / (bounds.maxX - bounds.minX || 1), (height - inset * 2) / (bounds.maxY - bounds.minY || 1));
  const screenX = (x: number) => width / 2 + (x - (in3D ? 0 : (bounds.minX + bounds.maxX) / 2)) * scale;
  const screenY = (y: number) => height / 2 - (y - (in3D ? 0 : (bounds.minY + bounds.maxY) / 2)) * scale;
  const orient = (point: Point) => in3D ? rotate(point, azimuth * Math.PI / 180, elevation * Math.PI / 180) : point;
  const position = (point: Point) => {
    const oriented = orient(point);
    return { x: screenX(oriented.x), y: screenY(oriented.y), depth: oriented.z ?? 0 };
  };
  const variance = in3D ? space.explained_variance_ratio : projection.explained_variance_ratio ?? [];
  const drawing = ranked.map((point, index) => ({ ...point, index, screen: position(point) }))
    .sort((a, b) => Number(a.chunk_id === inspected) - Number(b.chunk_id === inspected) || a.screen.depth - b.screen.depth);
  const queryPosition = query && position(query);
  const go = (next: string, index: number) => {
    onInspect(next);
    setPage(Math.floor(index / pointsPerPage));
  };
  const mapName = in3D ? "3D passage vector map" : "Passage vector map";
  return <figure className="kb-stack kb-projection">
    <figcaption><h3>Passage vector map</h3>
      <p className="section__note">Each dot is one saved passage vector. The diamond marks the question. The map uses directions that capture variation among the passage vectors. The rank uses cosine similarity across all {projection.source_dimensions} coordinates.</p>
    </figcaption>
    <VisualReading
      what={`A compressed map of ${projection.valid_passage_count} usable passage vectors. Each original vector has ${projection.source_dimensions} numbers; this view displays ${in3D ? 3 : 2} calculated directions.`}
      how="Dots are passages; the diamond is the question. A ring marks an inspected passage or one selected for input review. Selection does not confirm that its text fitted into the answer model’s context window. The axes summarise variation in the vectors; they are not named topics or percentages of meaning."
      why="Select a dot to connect a spatial pattern to the actual passage text and its retrieval score. Use the full-vector score to judge the recorded ranking."
      notice={selectedIndex >= 0 ? `Selected passage ${short(ranked[selectedIndex]!.chunk_id)} has recorded rank ${ranked[selectedIndex]!.rank ?? "unavailable"} and full-vector cosine ${number(ranked[selectedIndex]!.score)}.`
        : `Showing ${points.length} retained passage points. Choose one to connect its location to its original numerical score.`}
      source="PCA was fitted to the valid passage vectors from this saved search; the question was placed using those same directions. Rotation changes the view, not the vectors or ranks."
      limits="Nearness on this small map can differ from similarity in the full vector space. A cluster does not prove that the encoder understands a subject, that a passage answers the question or that the answer model will use it correctly."
    />
    {(has3D || space) && <div className="kb-actions" role="group" aria-label="Passage map dimensions">
      <button type="button" className="button button--small" aria-pressed={!in3D} data-no-explain="view" onClick={() => setMode("2D")}>2D passage map</button>
      <button type="button" className="button button--small" aria-pressed={in3D} disabled={!has3D} data-no-explain="view"
        onClick={() => setMode("3D")}>3D passage map</button>
      {!has3D && <span className="section__note">The passage vectors have no independent third axis.</span>}
    </div>}
    {in3D && <div className="kb-fields">
      <Explained id="knowledge.map.azimuth">
        {control => <label>Rotate map horizontally<input {...control} type="range" min={-180} max={180} step={5} value={azimuth}
          onChange={event => setAzimuth(Number(event.target.value))} /></label>}
      </Explained>
      <Explained id="knowledge.map.elevation">
        {control => <label>Rotate map vertically<input {...control} type="range" min={-90} max={90} step={5} value={elevation}
          onChange={event => setElevation(Number(event.target.value))} /></label>}
      </Explained>
      <Explained id="knowledge.map.zoom">
        {control => <label>Zoom map<input {...control} type="range" min={50} max={200} step={10} value={zoom}
          onChange={event => setZoom(Number(event.target.value))} /></label>}
      </Explained>
      <Explained action="knowledge.map.reset">
        {control => <button {...control} type="button" className="button button--small" onClick={() => {
          setAzimuth(initialAzimuth); setElevation(initialElevation); setZoom(100);
        }}>Reset 3D view</button>}
      </Explained>
    </div>}
    <p className="section__note">Select a passage dot to see its source text, score and vector. Use the arrow keys to move between passage ranks.</p>
    <svg className="kb-projection-chart" viewBox={`0 0 ${width} ${height}`} role="group" aria-label={mapName}>
      <rect className="kb-map-track" width={width} height={height} rx={8} />
      {in3D ? [{ x: radius, y: 0 }, { x: 0, y: radius }, { x: 0, y: 0, z: radius }].map((axis, i) => {
        const end = position(axis);
        const negative = position({ x: -axis.x, y: -axis.y, z: -(axis.z ?? 0) });
        return <g key={i}><line className="kb-projection-axis" x1={negative.x} y1={negative.y} x2={end.x} y2={end.y} />
          <text x={end.x + 4} y={Math.max(15, Math.min(height - 5, end.y))}>PCA {i + 1}</text></g>;
      }) : <>
        <path className="kb-projection-axis" d={`M 0 ${screenY(0)} H ${width} M ${screenX(0)} 0 V ${height}`} />
        <text x={width - 8} y={height - 9} textAnchor="end">PCA 1</text>
        <text x={8} y={22}>PCA 2</text>
      </>}
      {drawing.map(point => {
        const selected = point.chunk_id === inspected;
        const description = point.rank === null ? `Passage ${short(point.chunk_id)}` : `Passage at rank ${point.rank}`;
        return <g key={point.chunk_id} ref={node => { if (node) refs.current.set(point.chunk_id, node); else refs.current.delete(point.chunk_id); }}
          role="button" data-no-explain="selection" aria-label={`${description} on the ${in3D ? "3D " : ""}map`}
          aria-pressed={selected} data-projection-x={point.x} data-projection-y={point.y}
          data-projection-z={point.z} tabIndex={point.index === anchorIndex ? 0 : -1} className="kb-projection-point"
          transform={`translate(${point.screen.x}, ${point.screen.y})`} onClick={() => go(point.chunk_id, point.index)}
          onKeyDown={event => {
            if (event.key === "Enter" || event.key === " ") { event.preventDefault(); go(point.chunk_id, point.index); }
            const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 :
              event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
            if (step) {
              event.preventDefault();
              const index = (point.index + step + ranked.length) % ranked.length;
              const next = ranked[index];
              if (next) { go(next.chunk_id, index); refs.current.get(next.chunk_id)?.focus(); }
            }
          }}>
          <title>{description}, PCA 1 {point.x}, PCA 2 {point.y}{in3D && `, PCA 3 ${point.z}`}, cosine {number(point.score)}</title>
          <circle r="14" className="kb-projection-hit" />
          {(selected || chosen.includes(point.chunk_id)) && <circle r="9" className="kb-projection-ring" />}
          <circle r="5" className="kb-projection-dot" />
        </g>;
      })}
      {query && queryPosition && <g className="kb-projection-query" transform={`translate(${queryPosition.x}, ${queryPosition.y})`}
        role="img" aria-label="Question on the map" data-projection-x={query.x} data-projection-y={query.y}>
        <path d="M 0 -8 L 8 0 L 0 8 L -8 0 Z" />
        <text x={queryPosition.x > width - 100 ? -11 : 11} y="-5" textAnchor={queryPosition.x > width - 100 ? "end" : "start"}>Question</text>
      </g>}
    </svg>
    <p className="section__note">{variance.map((value, i) => `PCA ${i + 1} shows ${pct(value)} of passage variation. `)}
      Coordinates are in centred embedding units. Distances on the map can differ from full-vector similarity.
      {!query && " The question had no usable vector to show."}</p>
    {(in3D || level !== "Beginner") && <div className="kb-stack">
      <Table label={in3D ? "Three-axis coordinates" : "Projected passage coordinates"}
        headings={["Item", "PCA 1", "PCA 2", ...(in3D ? ["PCA 3"] : []), `${projection.source_dimensions}-coordinate cosine`, "Selected for input review"]}>
        {query && <tr><th scope="row">Question</th><td>{query.x}</td><td>{query.y}</td>
          {in3D && <td>{query.z}</td>}<td>—</td><td>—</td></tr>}
        {ranked.slice(page * pointsPerPage, (page + 1) * pointsPerPage).map((point, index) =>
          <tr key={point.chunk_id} data-selected={point.chunk_id === inspected}>
            <th scope="row"><button type="button" className="button button--small" aria-pressed={point.chunk_id === inspected} data-no-explain="selection"
              onClick={() => go(point.chunk_id, page * pointsPerPage + index)}>Inspect mapped {point.rank === null ? short(point.chunk_id) : `rank ${point.rank}`}</button></th>
            <td>{point.x}</td><td>{point.y}</td>{in3D && <td>{point.z}</td>}
            <td>{number(point.score)}</td><td>{chosen.includes(point.chunk_id) ? "Selected" : "—"}</td>
          </tr>)}
      </Table>
      <Pages page={page} total={ranked.length} onPage={setPage} />
    </div>}
  </figure>;
}

function Pages({ page, total, onPage }: { page: number; total: number; onPage: (value: number) => void }) {
  if (total <= pointsPerPage) return null;
  return <div className="kb-actions">
    <button className="button button--small" type="button" data-no-explain="paging" disabled={page === 0} onClick={() => onPage(page - 1)}>Previous mapped passages</button>
    <span>{page * pointsPerPage + 1}–{Math.min(total, (page + 1) * pointsPerPage)} of {total}</span>
    <button className="button button--small" type="button" data-no-explain="paging" disabled={(page + 1) * pointsPerPage >= total}
      onClick={() => onPage(page + 1)}>Next mapped passages</button>
  </div>;
}
