import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { Explained } from "../../../components/ControlHelp";
import { pieceLabel, type Coordinates, type Frame, type TokenPiece } from "./embeddingsApi";

import { cameraKeys, homeCamera, moveCamera, offset, rotate, type Camera, type Dimension } from "./plotCamera";
export { homeCamera, moveCamera, type Camera, type Dimension } from "./plotCamera";

const plotWidth = 320;
const plotHeight = 256;
const plotRadius = 100;
/** Up to this many points carry their piece as a visible label; more would overlap into noise. */
export const labelledPoints = 40;

export function CameraControls({ camera, dimension, onChange }: {
  camera: Camera; dimension: Dimension; onChange: (camera: Camera) => void;
}) {
  const directions = ["left", "up", "down", "right"] as const;
  return <div className="embeddings-controls" role="group" aria-label="Embedding camera controls">
    {dimension === 3 && directions.map(direction => <button className="button button--small" type="button" data-no-explain="view" key={direction}
      onClick={() => onChange(moveCamera(camera, direction, dimension))}>Rotate {direction}</button>)}
    {directions.map(direction => <button className="button button--small" type="button" data-no-explain="view" key={direction}
      onClick={() => onChange(moveCamera(camera, direction, dimension, true))}>Pan {direction}</button>)}
    <button className="button button--small" type="button" data-no-explain="view" onClick={() => onChange(moveCamera(camera, "zoom-in", dimension))}>Zoom in</button>
    <button className="button button--small" type="button" data-no-explain="view" onClick={() => onChange(moveCamera(camera, "zoom-out", dimension))}>Zoom out</button>
    <Explained action="microscope.embeddings.camera_reset">
      {control => <button {...control} className="button button--small" type="button" onClick={() => onChange(homeCamera)}>Reset camera</button>}
    </Explained>
  </div>;
}

function shortLabel(label: string) {
  return [...label].length > 7 ? `${[...label].slice(0, 6).join("")}…` : label;
}

export function EmbeddingPlot({ frame, label, dimension, radius, visible, pieces, selected, groups, activeAxes, camera, controlsId,
  onCamera, onSelect }: {
  frame: Frame; label: string; dimension: Dimension; radius: number; visible: readonly number[]; pieces: readonly TokenPiece[];
  selected?: number; groups: readonly ReadonlySet<number>[]; activeAxes: number; camera: Camera; controlsId: string;
  onCamera: (camera: Camera) => void; onSelect: (id: number) => void;
}) {
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const unit = plotRadius / (radius || 1) * camera.zoom;

  function screenPoint(coordinate: Coordinates): Coordinates {
    const [x, y, z] = rotate(coordinate, camera, dimension);
    return [plotWidth / 2 + x * unit + camera.x, plotHeight / 2 - y * unit + camera.y, z];
  }

  function keyDown(event: KeyboardEvent<SVGSVGElement>) {
    const command = cameraKeys[event.key];
    if (!command || event.altKey || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    onCamera(moveCamera(camera, command, dimension, event.shiftKey));
  }

  function startDrag(event: PointerEvent<SVGSVGElement>) {
    if (event.button !== 0 || (event.target instanceof Element && event.target.closest("[data-token-id]"))) return;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function moveDrag(event: PointerEvent<SVGSVGElement>) {
    const last = drag.current;
    if (!last || last.id !== event.pointerId) return;
    const scale = plotWidth / Math.max(1, event.currentTarget.getBoundingClientRect().width);
    const panOnly = dimension === 2 || event.shiftKey;
    const movement = panOnly ? scale : scale * 0.015;
    onCamera(offset(camera, (event.clientX - last.x) * movement, (event.clientY - last.y) * movement, panOnly));
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
  }

  const points = visible.map(id => ({ id, point: screenPoint(frame.coordinates[id]!) }))
    .sort((a, b) => a.point[2] - b.point[2] || a.id - b.id);
  const axes = [[radius || 1, 0, 0], [0, radius || 1, 0], [0, 0, radius || 1]] as const;
  return <svg className="embedding-plot" viewBox={`0 0 ${plotWidth} ${plotHeight}`} role="img" tabIndex={0}
    aria-label={`${dimension}D map, ${label}`} aria-describedby={controlsId} onKeyDown={keyDown}
    onPointerDown={startDrag} onPointerMove={moveDrag} onPointerUp={() => { drag.current = null; }}
    onLostPointerCapture={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
    {axes.slice(0, Math.min(activeAxes, dimension)).map((axis, index) => {
      const [x, y] = screenPoint(axis);
      const [a, b] = screenPoint([-axis[0], -axis[1], -axis[2]]);
      return <g className="embedding-plot__axis" key={index}>
        <line x1={a} y1={b} x2={x} y2={y} />
        <text x={x + 5} y={y - 5}>PC {index + 1}</text>
      </g>;
    })}
    {points.map(({ id, point: [x, y] }) => {
      const first = groups[0]?.has(id), second = groups[1]?.has(id);
      return <g key={id} data-token-id={id} data-selected={selected === id} className="embedding-plot__piece"
        transform={`translate(${x.toFixed(3)} ${y.toFixed(3)})`} onClick={() => onSelect(id)}>
        <title>{`ID ${id}, ${pieceLabel(pieces[id]!)}`}</title>
        <circle r={8} className="embedding-plot__hit" />
        {first && <rect className="embedding-plot__first" x={-5} y={-5} width={10} height={10} />}
        {second && <path className="embedding-plot__second" d="M0 -8 L8 0 L0 8 L-8 0 Z" />}
        <circle r={selected === id ? 4 : 2.8} className="embedding-plot__point" />
        {selected === id && <circle r={7} className="embedding-plot__ring" />}
        {points.length <= labelledPoints && <text className="embedding-plot__label" x={5} y={-4} aria-hidden="true">
          {shortLabel(pieceLabel(pieces[id]!))}</text>}
      </g>;
    })}
  </svg>;
}
