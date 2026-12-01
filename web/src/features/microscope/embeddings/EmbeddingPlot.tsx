import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { pieceLabel, type Coordinates, type Frame, type TokenPiece } from "./embeddingsApi";

export type Dimension = 2 | 3;
export type Camera = Readonly<{ yaw: number; pitch: number; zoom: number; x: number; y: number }>;
export const homeCamera: Camera = { yaw: -0.56, pitch: 0.32, zoom: 1, x: 0, y: 0 };
const plotWidth = 320;
const plotHeight = 256;
const plotRadius = 100;
const rotation = 0.17;
const pan = 12;

type Move = "left" | "right" | "up" | "down" | "zoom-in" | "zoom-out" | "reset";

function bounded(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function rotate(point: Coordinates, { yaw, pitch }: Camera, dimension: Dimension): Coordinates {
  if (dimension === 2) return [point[0], point[1], 0];
  const [x, y, z] = point;
  const horizontal = x * Math.cos(yaw) + z * Math.sin(yaw);
  const away = z * Math.cos(yaw) - x * Math.sin(yaw);
  return [horizontal, y * Math.cos(pitch) - away * Math.sin(pitch), y * Math.sin(pitch) + away * Math.cos(pitch)];
}

function offset(camera: Camera, x: number, y: number, panOnly: boolean): Camera {
  if (panOnly) return { ...camera, x: bounded(camera.x + x, -240, 240), y: bounded(camera.y + y, -240, 240) };
  return { ...camera, yaw: (camera.yaw + x) % (2 * Math.PI), pitch: bounded(camera.pitch + y, -Math.PI / 2, Math.PI / 2) };
}

export function moveCamera(camera: Camera, command: Move, dimension: Dimension, panOnly = false): Camera {
  if (command === "reset") return homeCamera;
  if (command === "zoom-in" || command === "zoom-out") {
    return { ...camera, zoom: bounded(camera.zoom * (command === "zoom-in" ? 1.25 : 0.8), 0.5, 8) };
  }
  const moving = dimension === 2 || panOnly;
  const step = moving ? pan : rotation;
  const x = command === "left" ? -step : command === "right" ? step : 0;
  const y = command === "up" ? -step : command === "down" ? step : 0;
  return offset(camera, x, y, moving);
}

const keys: Record<string, Move> = {
  ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down",
  "+": "zoom-in", "=": "zoom-in", "-": "zoom-out", Home: "reset",
};

export function CameraControls({ camera, dimension, onChange }: {
  camera: Camera; dimension: Dimension; onChange: (camera: Camera) => void;
}) {
  const directions = ["left", "up", "down", "right"] as const;
  return <div className="embeddings-controls" role="group" aria-label="Embedding camera controls">
    {dimension === 3 && directions.map(direction => <button className="button button--small" type="button" key={direction}
      onClick={() => onChange(moveCamera(camera, direction, dimension))}>Rotate {direction}</button>)}
    {directions.map(direction => <button className="button button--small" type="button" key={direction}
      onClick={() => onChange(moveCamera(camera, direction, dimension, true))}>Pan {direction}</button>)}
    <button className="button button--small" type="button" onClick={() => onChange(moveCamera(camera, "zoom-in", dimension))}>Zoom in</button>
    <button className="button button--small" type="button" onClick={() => onChange(moveCamera(camera, "zoom-out", dimension))}>Zoom out</button>
    <button className="button button--small" type="button" onClick={() => onChange(homeCamera)}>Reset camera</button>
  </div>;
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
    const command = keys[event.key];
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
      </g>;
    })}
  </svg>;
}
