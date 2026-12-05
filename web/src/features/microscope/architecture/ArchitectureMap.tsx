import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { ControlHelp, useExplained } from "../../../components/ControlHelp";
import { architecturePath, type ArchitectureModel, type ArchitectureNode } from "./architectureModel";

const ZOOM_FACTOR = 1.25;
const MAX_ZOOM = 2;
const MIN_ZOOM = 0.65;
// Until the person zooms, a map a little wider than its frame is shown fitted, as long as
// its body text (--text-md, 13 px) stays at least the smallest type size (--text-xs,
// 11 px). Text width depends on the system font, so the same map can fit on one machine
// and not on another; a map that needs more shrinking than this scrolls at 100% instead.
const AUTO_FIT = 11 / 13;
const PAN = 72;

interface Props {
  model: ArchitectureModel;
  selected?: string | undefined;
  onSelect: (id: string) => void;
  onExpand?: (trigger: HTMLButtonElement) => void;
}

function StagePreview({ node, model }: { node: ArchitectureNode; model: ArchitectureModel }) {
  const shape = model.shape;
  if (node.id === "input") return <span>Up to {shape.block_size} pieces</span>;
  if (node.id === "output") return <span className="architecture-map__block">
    <span>{shape.vocab_size} scores per piece</span>
    <span>{shape.tie_weights ? "Shared token table" : "Separate output table"}</span>
  </span>;
  if (node.id === "embedding") {
    return <span>{shape.use_position ? "Token + position rows" : "Token rows"} · {shape.n_embd} wide</span>;
  }
  if (node.id === "final-norm") return <span>{shape.use_layer_norm ? "Scale and shift" : "Pass-through"}</span>;
  return <span className="architecture-map__block">
    <span>{shape.use_layer_norm && "Normalise → "}{shape.n_head} {shape.n_head === 1 ? "head" : "heads"} in parallel</span>
    <span>{shape.use_causal_mask ? "Current and earlier positions" : "All input positions"}</span>
    {shape.use_residual && <span className="architecture-map__shortcut">↳ Add incoming rows</span>}
    {shape.use_mlp && <>
      <span>↓ {shape.use_layer_norm && "Normalise → "}Feed forward</span>
      {shape.use_residual && <span className="architecture-map__shortcut">↳ Add incoming rows</span>}
    </>}
  </span>;
}

export function ArchitectureMap({ model, selected, onSelect, onExpand }: Props) {
  const fitHelp = useExplained("microscope.map.fit", "action");
  const path = selected ? architecturePath(model.nodes, selected) : [];
  const active = path.at(-1);
  const viewport = useRef<HTMLDivElement>(null);
  const flow = useRef<HTMLOListElement>(null);
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  const [geometry, setGeometry] = useState({ width: 0, height: 0, viewportWidth: 0 });
  // null: the person has not zoomed, so the map follows its frame (see AUTO_FIT).
  const [chosenZoom, setZoom] = useState<number | null>(null);
  const fit = geometry.width && geometry.viewportWidth ? Math.min(1, geometry.viewportWidth / geometry.width) : 1;
  const zoom = chosenZoom ?? (fit >= AUTO_FIT ? fit : 1);

  useEffect(() => {
    const content = flow.current;
    const region = viewport.current;
    if (!content || !region) return;
    function measure() {
      if (!content || !region) return;
      setGeometry({ width: content.offsetWidth, height: content.offsetHeight, viewportWidth: region.clientWidth });
    }
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(content);
    observer.observe(region);
    return () => observer.disconnect();
  }, []);

  function changeZoom(factor: number) {
    setZoom(Math.max(Math.min(MIN_ZOOM, fit), Math.min(MAX_ZOOM, zoom * factor)));
  }

  function reset() {
    setZoom(fit);
    viewport.current?.scrollTo(0, 0);
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.target !== event.currentTarget) return;
    const offsets: Record<string, [left: number, top: number]> = {
      ArrowLeft: [-PAN, 0], ArrowRight: [PAN, 0], ArrowUp: [0, -PAN], ArrowDown: [0, PAN],
    };
    if (event.key in offsets) event.currentTarget.scrollBy(...offsets[event.key]!);
    else if (event.key === "+" || event.key === "=") changeZoom(ZOOM_FACTOR);
    else if (event.key === "-") changeZoom(1 / ZOOM_FACTOR);
    else if (event.key === "0") reset();
    else return;
    event.preventDefault();
  }

  function startPan(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0 || event.pointerType === "touch" ||
        (event.target instanceof Element && event.target.closest("button"))) return;
    const { scrollLeft: left, scrollTop: top } = event.currentTarget;
    drag.current = { x: event.clientX, y: event.clientY, left, top };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    const start = drag.current;
    if (!start) return;
    event.currentTarget.scrollTo(start.left + start.x - event.clientX, start.top + start.y - event.clientY);
  }

  function stopPan() {
    drag.current = null;
  }

  return <div className="architecture-map">
    <div className="architecture-map__tools" role="group" aria-label="Map controls">
      <button className="button button--small" type="button" data-no-explain="view" onClick={() => changeZoom(1 / ZOOM_FACTOR)}
        disabled={zoom <= Math.min(MIN_ZOOM, fit)}>Zoom out</button>
      <button className="button button--small" type="button" data-no-explain="view" onClick={() => changeZoom(ZOOM_FACTOR)}
        disabled={zoom === MAX_ZOOM}>Zoom in</button>
      <button className="button button--small" type="button" {...fitHelp.control} data-action="microscope.map.fit" onClick={reset}>Fit map</button>
      <output className="architecture-map__zoom" aria-label="Map zoom">{Math.round(zoom * 100)}%</output>
      {onExpand && <button className="button button--small architecture-map__expand" type="button" data-no-explain="disclosure"
        onClick={event => onExpand(event.currentTarget)}>Expand map</button>}
    </div>
    <div className="architecture-map__viewport" ref={viewport} role="region" aria-label="Architecture map" tabIndex={0}
      onKeyDown={onKeyDown} onPointerDown={startPan} onPointerMove={move} onPointerUp={stopPan}
      onPointerCancel={stopPan} onLostPointerCapture={stopPan}>
      <div className="architecture-map__sizer" style={geometry.width
        ? { inlineSize: Math.ceil(geometry.width * zoom), blockSize: Math.ceil(geometry.height * zoom) } : undefined}>
        <ol className="architecture-map__flow" ref={flow} style={{ transform: `scale(${zoom})` }}>
          {model.nodes.map((node, index) => <li className="architecture-map__stage" key={node.id}>
            <button className="architecture-map__node" data-component={node.id} data-no-explain="selection"
              type="button" aria-pressed={path[0]?.id === node.id} aria-label={`Inspect ${node.title}`} onClick={() => onSelect(node.id)}>
              <strong>{node.title}</strong>
              <StagePreview node={node} model={model} />
            </button>
            {index < model.nodes.length - 1 && <span className="architecture-map__arrow" aria-hidden="true">→</span>}
          </li>)}
        </ol>
      </div>
    </div>
    {active && <div className="architecture-map__tools" role="group" aria-label="Selected component">
      {path.slice(0, -1).map(node => <button type="button" className="button button--small" key={node.id} data-no-explain="selection"
        onClick={() => onSelect(node.id)}>{node.title}</button>)}
      <strong>{active.title}</strong>
      {active.children.map(node => <button type="button" className="button button--small" key={node.id} data-no-explain="selection"
        onClick={() => onSelect(node.id)} aria-label={`Inspect ${node.title}`}>{node.title}</button>)}
    </div>}
    <ControlHelp {...fitHelp.help} />
    <p className="architecture-map__hint">Drag or use the arrow keys to move around the map. Use + and − to zoom and 0 to fit it.</p>
  </div>;
}
