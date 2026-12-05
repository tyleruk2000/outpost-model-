/**
 * The vocabulary map: every token's embedding squashed to two numbers (PCA, worked
 * out on the server), drawn as a scatter plot. The prompt's tokens are always
 * labelled, the chosen one most strongly; any other token is named on hover.
 *
 * Zoom with the buttons, or the wheel with Ctrl or ⌘ held (or once the map is
 * focused), pan by dragging; with the map focused, the arrow keys pan, + and - zoom
 * and 0 goes back to the whole map.
 *
 * `VocabScatter` draws any such points: the timeline gives it one frame of a run's
 * map at a time, all within the same bounds, so a frame that spreads out is drawn
 * wider rather than stretched to fill the plot.
 */

import { useQuery } from "@tanstack/react-query";
import { type KeyboardEvent, type PointerEvent, type ReactNode, useEffect, useId, useMemo, useRef, useState } from "react";
import type { Token, VocabPoint } from "../../api/types";
import { formatValue } from "../../components/chart";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import { vocabMapQuery } from "./queries";
import "./vocabMap.css";

const HEIGHT = 320;
const PAD = 16;
const DEFAULT_WIDTH = 480;
const MIN_ZOOM = 1;
const MAX_ZOOM = 40;
const PAN_STEP = 40;
/** How close, in screen pixels, the pointer must be to a point to name it. */
const HOVER_RADIUS = 12;

interface View {
  zoom: number;
  x: number;
  y: number;
}

const WHOLE: View = { zoom: 1, x: 0, y: 0 };

function useWidth(fallback: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const element = ref.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver((entries) => {
      const measured = entries[0]?.contentRect.width;
      if (measured && measured > 0) setWidth(Math.round(measured));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

/** Zoom by `factor` about the screen point (`cx`, `cy`), which stays where it is. */
function zoomAbout(view: View, factor: number, cx: number, cy: number): View {
  const zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, view.zoom * factor));
  const applied = zoom / view.zoom;
  return { zoom, x: cx - (cx - view.x) * applied, y: cy - (cy - view.y) * applied };
}

/** The tokens nearest `id` on the map (not in the full embedding: that is what neighbours are for). */
function nearestOnMap(points: VocabPoint[], id: number, count: number): VocabPoint[] {
  const from = points[id];
  if (!from) return [];
  return points
    .filter((point) => point.id !== id)
    .map((point) => ({ point, distance: (point.x - from.x) ** 2 + (point.y - from.y) ** 2 }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, count)
    .map((entry) => entry.point);
}

export interface VocabMapProps {
  runId: string;
  step: number;
  tokens: Token[];
  position: number;
}

export function VocabMap({ runId, step, tokens, position }: VocabMapProps) {
  const query = useQuery(vocabMapQuery(runId, step));
  if (query.isPending) return <Loading label="Placing the vocabulary on a map" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  return <VocabScatter points={query.data} tokens={tokens} position={position} />;
}

/** The data range a map is drawn over. */
export interface MapBounds {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

/** The smallest bounds holding every point of every list. */
export function boundsOf(lists: { x: number; y: number }[][]): MapBounds {
  let [x0, x1, y0, y1] = [Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY];
  for (const points of lists) {
    for (const point of points) {
      x0 = Math.min(x0, point.x);
      x1 = Math.max(x1, point.x);
      y0 = Math.min(y0, point.y);
      y1 = Math.max(y1, point.y);
    }
  }
  return { x0, x1, y0, y1 };
}

export interface VocabScatterProps {
  /** One point per token, in id order (`points[id]`). */
  points: VocabPoint[];
  /** The prompt's tokens, labelled on the map. */
  tokens: Token[];
  /** The chosen token's index in `tokens`, labelled most strongly. */
  position: number;
  /** The range to draw over; by default the points' own, so they fill the plot. */
  bounds?: MapBounds;
  /** The caption's first sentence, in place of the default. */
  caption?: ReactNode;
  /** While the points are drawn between two real frames: hovering reads nothing out, since no point there is data. */
  moving?: boolean;
  /**
   * Draw both axes to one scale, so distances on screen keep their proportions (the
   * timeline's frames are only turned, and turning keeps distances); by default each
   * axis is stretched to fill the plot, which uses the space but distorts distances.
   */
  equalScale?: boolean;
}

export function VocabScatter({ points, tokens, position, bounds, caption, moving = false, equalScale = false }: VocabScatterProps) {
  const [frameRef, width] = useWidth(DEFAULT_WIDTH);
  const [view, setView] = useState<View>(WHOLE);
  const [hover, setHover] = useState<VocabPoint | null>(null);
  const drag = useRef<{ x: number; y: number; view: View } | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const captionId = useId();

  // Data coordinates to pixels at zoom 1: the whole vocabulary (or the bounds given) fills the plot.
  const layout = useMemo(() => {
    if (points.length === 0) return null;
    const { x0, x1, y0, y1 } = bounds ?? boundsOf([points]);
    const spanX = x1 - x0 || 1;
    const spanY = y1 - y0 || 1;
    // Pixels per unit along each axis; with `equalScale`, the smaller for both, the
    // points centred in the plot.
    let scaleX = (width - 2 * PAD) / spanX;
    let scaleY = (HEIGHT - 2 * PAD) / spanY;
    if (equalScale) scaleX = scaleY = Math.min(scaleX, scaleY);
    const offsetX = PAD + (width - 2 * PAD - spanX * scaleX) / 2;
    const offsetY = PAD + (HEIGHT - 2 * PAD - spanY * scaleY) / 2;
    const toX = (x: number) => offsetX + (x - x0) * scaleX;
    // Up is larger on the map, as on any chart.
    const toY = (y: number) => HEIGHT - offsetY - (y - y0) * scaleY;
    const placed = points.map((point) => ({ point, px: toX(point.x), py: toY(point.y) }));
    // Every point in one path of zero-length strokes with round ends: one element however large the vocabulary.
    const path = placed.map(({ px, py }) => `M${px.toFixed(1)},${py.toFixed(1)}h0`).join("");
    return { placed, path };
  }, [points, width, bounds, equalScale]);

  const drawn = layout !== null;
  // The wheel zooms the map only with Ctrl or ⌘ held, or once the map has focus, so
  // scrolling the page over it still scrolls the page. Then it must not scroll the
  // page as well, which React's (passive) wheel listener cannot prevent.
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onWheel = (event: WheelEvent) => {
      if (!(event.ctrlKey || event.metaKey || document.activeElement === svg)) return;
      event.preventDefault();
      const box = svg.getBoundingClientRect();
      const factor = event.deltaY < 0 ? 1.25 : 0.8;
      setView((current) => zoomAbout(current, factor, event.clientX - box.left, event.clientY - box.top));
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, [drawn]);

  if (!layout) return <p className="explore-panel__note">The vocabulary is empty.</p>;

  const screen = (px: number, py: number) => ({ x: view.x + px * view.zoom, y: view.y + py * view.zoom });
  const promptIds = new Set(tokens.map((token) => token.id));
  const chosen = tokens[position];
  const labelled = layout.placed.filter(({ point }) => promptIds.has(point.id));

  const onPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const sx = event.clientX - box.left;
    const sy = event.clientY - box.top;
    if (drag.current) {
      const start = drag.current;
      setView({ ...start.view, x: start.view.x + (event.clientX - start.x), y: start.view.y + (event.clientY - start.y) });
      return;
    }
    if (moving) return;
    let best: VocabPoint | null = null;
    let bestDistance = HOVER_RADIUS ** 2;
    for (const { point, px, py } of layout.placed) {
      const at = screen(px, py);
      const distance = (at.x - sx) ** 2 + (at.y - sy) ** 2;
      if (distance < bestDistance) {
        bestDistance = distance;
        best = point;
      }
    }
    setHover(best);
  };

  const onKeyDown = (event: KeyboardEvent) => {
    const middle = { x: width / 2, y: HEIGHT / 2 };
    const moves: Record<string, () => View> = {
      ArrowLeft: () => ({ ...view, x: view.x + PAN_STEP }),
      ArrowRight: () => ({ ...view, x: view.x - PAN_STEP }),
      ArrowUp: () => ({ ...view, y: view.y + PAN_STEP }),
      ArrowDown: () => ({ ...view, y: view.y - PAN_STEP }),
      "+": () => zoomAbout(view, 1.5, middle.x, middle.y),
      "=": () => zoomAbout(view, 1.5, middle.x, middle.y),
      "-": () => zoomAbout(view, 1 / 1.5, middle.x, middle.y),
      "0": () => WHOLE,
    };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    setView(move());
  };

  const zoomButton = (factor: number) => () => setView(zoomAbout(view, factor, width / 2, HEIGHT / 2));
  const near = chosen ? nearestOnMap(points, chosen.id, 3) : [];
  const chosenPoint = chosen ? points[chosen.id] : undefined;
  const hovered = hover && !moving ? layout.placed[hover.id] : undefined;

  return (
    <figure className="vocab-map">
      <div className="vocab-map__tools">
        <button type="button" className="button button--small" data-no-explain="view" onClick={zoomButton(1.5)} disabled={view.zoom >= MAX_ZOOM}>
          Zoom in
        </button>
        <button type="button" className="button button--small" data-no-explain="view" onClick={zoomButton(1 / 1.5)} disabled={view.zoom <= MIN_ZOOM}>
          Zoom out
        </button>
        <button type="button" className="button button--small" data-no-explain="view" onClick={() => setView(WHOLE)} disabled={view === WHOLE}>
          Whole map
        </button>
        <span className="vocab-map__zoom num">×{formatValue(view.zoom)}</span>
        <span className="vocab-map__hint">Drag to move; Ctrl or ⌘ and the wheel to zoom (or click the map first).</span>
      </div>
      <div className="vocab-map__frame" ref={frameRef}>
        <svg
          ref={svgRef}
          className="vocab-map__svg"
          width={width}
          height={HEIGHT}
          role="group"
          aria-label={`Map of all ${formatCount(points.length)} tokens: arrow keys pan, + and - zoom, 0 shows the whole map`}
          aria-describedby={captionId}
          tabIndex={0}
          onKeyDown={onKeyDown}
          onPointerDown={(event) => {
            drag.current = { x: event.clientX, y: event.clientY, view };
            event.currentTarget.setPointerCapture?.(event.pointerId);
          }}
          onPointerUp={() => {
            drag.current = null;
          }}
          onPointerMove={onPointerMove}
          onPointerLeave={() => {
            drag.current = null;
            setHover(null);
          }}
        >
          <g transform={`translate(${view.x.toFixed(1)},${view.y.toFixed(1)}) scale(${view.zoom})`}>
            <path className="vocab-map__points" d={layout.path} />
          </g>
          {labelled.map(({ point, px, py }) => {
            const at = screen(px, py);
            const isChosen = chosen?.id === point.id;
            return (
              <g key={point.id} className={isChosen ? "vocab-map__mark vocab-map__mark--chosen" : "vocab-map__mark"} transform={`translate(${at.x.toFixed(1)},${at.y.toFixed(1)})`}>
                <circle r={isChosen ? 5 : 3.5} />
                <text x={7} dy="0.32em">
                  {visibleText(point.text) || "∅"}
                </text>
              </g>
            );
          })}
          {hovered && !promptIds.has(hovered.point.id) ? (
            <g className="vocab-map__mark vocab-map__mark--hover" transform={`translate(${screen(hovered.px, hovered.py).x.toFixed(1)},${screen(hovered.px, hovered.py).y.toFixed(1)})`}>
              <circle r={4} />
              <text x={7} dy="0.32em">
                {visibleText(hovered.point.text) || "∅"}
              </text>
            </g>
          ) : null}
        </svg>
      </div>
      <p className="vocab-map__readout" aria-live="polite">
        {moving
          ? "Between two saved steps: the points are drawn part-way, not read from either."
          : hover
            ? `id ${hover.id}: ${exactText(hover.text)} at (${formatValue(hover.x)}, ${formatValue(hover.y)})`
            : ""}
      </p>
      <figcaption className="vocab-map__caption" id={captionId}>
        {caption ?? <>{formatCount(points.length)} tokens, placed by the two directions in which their embeddings differ most; the prompt's tokens are labelled.</>}
        {chosen && chosenPoint && !moving ? (
          <>
            {" "}
            The chosen token <code>{exactText(chosen.text)}</code> is at ({formatValue(chosenPoint.x)}, {formatValue(chosenPoint.y)}); nearest to it on the map:{" "}
            {near.map((point) => exactText(point.text)).join(", ")}.
          </>
        ) : null}
      </figcaption>
    </figure>
  );
}
