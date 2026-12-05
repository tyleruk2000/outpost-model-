import { useId, useRef, type KeyboardEvent, type PointerEvent } from "react";
import { ControlHelp, useExplained } from "../../../components/ControlHelp";
import { cameraKeys, homeCamera, moveCamera, offset, type Camera } from "../embeddings/plotCamera";
import { projectArchitecture, spatialHeight, spatialWidth } from "./architectureLayout";
import type { ArchitectureModel } from "./architectureModel";

const directions = ["left", "up", "down", "right"] as const;
const stateLabels = { active: "Active", off: "Disabled", "pass-through": "Pass-through", unused: "Unused" };

export function ArchitectureSpatialMap({ model, selected, camera, onCamera, onSelect, onExpand }: {
  model: ArchitectureModel;
  selected: string | undefined;
  camera: Camera;
  onCamera: (camera: Camera) => void;
  onSelect: (id: string) => void;
  onExpand?: (trigger: HTMLButtonElement) => void;
}) {
  const id = useId();
  const fit = useExplained("microscope.map3d.fit", "action");
  const home = useExplained("microscope.map3d.reset", "action");
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const { projected, surfaces, path, children } = projectArchitecture(model, selected, camera);
  const byId = new Map(projected.map(box => [box.node.id, box]));
  function keys(event: KeyboardEvent<SVGSVGElement>) {
    const command = cameraKeys[event.key];
    if (!command || event.altKey || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    onCamera(moveCamera(camera, command, 3, event.shiftKey));
  }

  function startDrag(event: PointerEvent<SVGSVGElement>) {
    if (event.button !== 0 || (event.target instanceof Element && event.target.closest("[data-component]"))) return;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function moveDrag(event: PointerEvent<SVGSVGElement>) {
    const before = drag.current;
    if (before?.id !== event.pointerId) return;
    const scale = spatialWidth / Math.max(1, event.currentTarget.getBoundingClientRect().width);
    const factor = event.shiftKey ? scale : scale * 0.015;
    onCamera(offset(camera, (event.clientX - before.x) * factor, (event.clientY - before.y) * factor, event.shiftKey));
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
  }

  return <div className="architecture-map">
    <div className="architecture-map__tools" role="group" aria-label="Spatial map controls">
      {directions.map(direction => <button className="button button--small" key={direction} type="button" data-no-explain="view"
        onClick={() => onCamera(moveCamera(camera, direction, 3))}>Rotate {direction}</button>)}
      {directions.map(direction => <button className="button button--small" key={direction} type="button" data-no-explain="view"
        onClick={() => onCamera(moveCamera(camera, direction, 3, true))}>Pan {direction}</button>)}
      <button className="button button--small" type="button" data-no-explain="view" onClick={() => onCamera(moveCamera(camera, "zoom-out", 3))}>Zoom out</button>
      <button className="button button--small" type="button" data-no-explain="view" onClick={() => onCamera(moveCamera(camera, "zoom-in", 3))}>Zoom in</button>
      <button className="button button--small" type="button" {...fit.control} data-action="microscope.map3d.fit" onClick={() => onCamera({ ...camera, zoom: 1, x: 0, y: 0 })}>Fit map</button>
      <button className="button button--small" type="button" {...home.control} data-action="microscope.map3d.reset" onClick={() => onCamera(homeCamera)}>Reset camera</button>
      {onExpand && <button className="button button--small architecture-map__expand" type="button" data-no-explain="disclosure"
        onClick={event => onExpand(event.currentTarget)}>Expand map</button>}
    </div>
    <svg className="architecture-spatial-map" viewBox={`0 0 ${spatialWidth} ${spatialHeight}`} tabIndex={0}
      role="img" aria-label="Three-dimensional architecture" aria-describedby={id} onKeyDown={keys}
      onPointerDown={startDrag} onPointerMove={moveDrag} onPointerUp={() => { drag.current = null; }}
      onPointerCancel={() => { drag.current = null; }} onLostPointerCapture={() => { drag.current = null; }}>
      {projected.map((box, index) => {
        const previous = box.parent ? byId.get(box.parent) : projected[index - 1];
        return previous ? <line className="architecture-spatial-map__connection" key={box.node.id}
          x1={previous.centre[0]} y1={previous.centre[1]} x2={box.centre[0]} y2={box.centre[1]} /> : null;
      })}
      {surfaces.map(({ box, index, points }) => <polygon key={`${box.node.id}-${index}`} points={points}
        className="architecture-spatial-map__face" data-face={index % 3} data-state={box.node.state}
        data-selected={path.some(node => node.id === box.node.id)} data-component={box.node.id} onClick={() => onSelect(box.node.id)}>
        <title>{box.node.title} · {stateLabels[box.node.state]}</title>
      </polygon>)}
      {projected.map(box => <text key={box.node.id} x={box.centre[0]} y={box.centre[1]} textAnchor="middle">{box.index}</text>)}
    </svg>
    <ControlHelp {...fit.help} />
    <ControlHelp {...home.help} />
    <p id={id} className="architecture-map__hint">Boxes follow the model’s stages. Linked boxes below show the open branch. Their size and spacing describe the diagram. Use the arrows to rotate, Shift with the arrows to pan, + and − to zoom, or Home to reset.</p>
    {path.length > 1 && <p className="architecture-map__hint">{path.map(node => node.title).join(" → ")}</p>}
    <div className="architecture-map__tools" role="group" aria-label="Spatial map components">
      {[...model.nodes, ...children].map(node => <button key={node.id} className="button button--small" data-no-explain="selection"
        type="button" aria-pressed={path.some(part => part.id === node.id)} aria-label={`Inspect ${node.title}`}
        onClick={() => onSelect(node.id)}>
        {byId.get(node.id)?.index && `${byId.get(node.id)!.index}. `}{node.title} · {stateLabels[node.state]}
      </button>)}
    </div>
  </div>;
}
