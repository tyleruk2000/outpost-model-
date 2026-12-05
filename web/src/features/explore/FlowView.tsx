/**
 * The flow view: the whole forward pass of the person's own model on their own prompt
 * as one connected diagram (laid out by `flow.ts` from the trace and the attention),
 * after the main diagram of Transformer Explainer (Polo Club of Data Science, MIT
 * licence; ideas only, none of its code).
 *
 * - D3 does the zooming and panning (`d3-zoom`: drag to pan, Ctrl or ⌘ and scroll, or
 *   pinch, to zoom, and the buttons) and the curves (`d3-shape`); React draws the parts.
 *   The zoom is set on the drawing's group directly, so panning never re-renders it.
 * - The lines draw themselves in the order data flows, once (again with "Play
 *   again"); with reduced motion asked for, the diagram is simply all there.
 * - Hovering or focusing a part lights it and the lines into and out of it, and says
 *   its numbers in words under the diagram. Choosing a part opens its step below.
 * - Keyboard: the diagram is one stop in the tab order; the arrow keys move from part
 *   to part (left and right along the flow, up and down within a column, such as a
 *   block's heads), Enter or Space chooses, + and − zoom.
 */

import { select } from "d3-selection";
import { linkHorizontal } from "d3-shape";
import { type ZoomBehavior, type ZoomTransform, zoom, zoomIdentity } from "d3-zoom";
import { type CSSProperties, type KeyboardEvent, memo, useCallback, type RefObject, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { type FlowLayout, type FlowLink, type FlowNode } from "./flow";

const curve = linkHorizontal<unknown, [number, number]>()
  .source((pair) => (pair as [[number, number], [number, number]])[0])
  .target((pair) => (pair as [[number, number], [number, number]])[1]);

function pathOf(link: FlowLink): string {
  return curve([link.from, link.to] as unknown as never) ?? "";
}

const NARROW_FRAME = 480;
const MIN_READABLE_SCALE = 0.8;
const MAX_VIEW_HEIGHT = 560;
/** About how long the diagram takes to draw itself in, in milliseconds. */
const DRAW_IN_MS = 2400;
const MIN_VIEW_HEIGHT = 260;

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** The width of `element`, kept up to date as it changes. */
function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(800);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    if (element.clientWidth > 0) setWidth(element.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      if (element.clientWidth > 0) setWidth(element.clientWidth);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

const Links = memo(function Links({ links }: { links: FlowLink[] }) {
  return (
    <g className="flow__links" aria-hidden="true">
      {links.map((link) => (
        <path
          key={link.id}
          className={`flow__link flow__link--${link.kind}${link.weight === null ? " flow__link--unweighted" : ""}`}
          d={pathOf(link)}
          strokeWidth={link.width}
          pathLength={1}
          style={{ "--order": link.order } as CSSProperties}
          data-flow-link={link.kind}
          data-source={link.source}
          data-target={link.target}
        />
      ))}
    </g>
  );
});

/** The tokens' streams as each block reads them: a dot where each line meets a block. */
const Dots = memo(function Dots({ links }: { links: FlowLink[] }) {
  const dots = links.filter((link) => link.target.startsWith("dot-"));
  return (
    <g className="flow__dots" aria-hidden="true">
      {dots.map((link) => (
        <circle
          key={link.target}
          className={link.kind === "stream" ? "flow__dot flow__dot--stream" : "flow__dot"}
          cx={link.to[0]}
          cy={link.to[1]}
          r={link.kind === "stream" ? 4 : 2}
          data-dot={link.target}
          style={{ "--order": link.order } as CSSProperties}
        />
      ))}
    </g>
  );
});

function NodeShape({ node }: { node: FlowNode }) {
  const left = -node.w / 2;
  const top = -node.h / 2;
  if (node.kind === "block") {
    return (
      <>
        <rect className="flow__frame" x={left} y={top} width={node.w} height={node.h} rx={8} />
        <text className="flow__frame-label" x={left + 10} y={top + 16}>
          {node.label}
        </text>
      </>
    );
  }
  if (node.kind === "add") {
    return (
      <>
        <circle className="flow__shape flow__shape--add" r={node.w / 2} />
        <text className="flow__label flow__label--centre" y={1}>
          {node.label}
        </text>
      </>
    );
  }
  if (node.kind === "token") {
    return (
      <>
        <rect className="flow__hit" x={left} y={top} width={node.w} height={node.h} />
        <text className="flow__label flow__label--token" x={node.w / 2 - 6} y={1}>
          {node.label}
        </text>
      </>
    );
  }
  if (node.kind === "candidate") {
    return (
      <>
        <rect className="flow__hit" x={left} y={top} width={node.w} height={node.h} />
        <text className="flow__label flow__label--candidate" x={left + 4} y={1}>
          {node.label}
        </text>
        <rect className="flow__bar" x={left + 60} y={-5} width={Math.max(1, (node.prob ?? 0) * 90)} height={10} />
        <text className="flow__label flow__label--percent" x={left + 64 + (node.prob ?? 0) * 90} y={1}>
          {Math.round((node.prob ?? 0) * 100)}%
        </text>
      </>
    );
  }
  return (
    <>
      <rect className={`flow__shape flow__shape--${node.kind}`} x={left} y={top} width={node.w} height={node.h} rx={4} />
      <text className="flow__label flow__label--centre" y={1}>
        {node.label}
      </text>
    </>
  );
}

export interface FlowViewProps {
  layout: FlowLayout;
  /** The step open below, and its head, to mark the part it belongs to. */
  currentStep: number;
  head: number;
  onChoose: (node: FlowNode) => void;
}

export function FlowView({ layout, currentStep, head, onChoose }: FlowViewProps) {
  const [frameRef, viewWidth] = useWidth<HTMLDivElement>();
  const svgRef = useRef<SVGSVGElement>(null);
  const groupRef = useRef<SVGGElement>(null);
  const zoomRef = useRef<ZoomBehavior<SVGSVGElement, unknown> | null>(null);
  const transformRef = useRef<ZoomTransform>(zoomIdentity);
  const [active, setActive] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [play, setPlay] = useState(0);
  const [still] = useState(prefersReducedMotion);
  const readoutId = useId();
  const keysId = useId();
  const { nodes, links } = layout;

  // On a narrow screen start with a readable part of the drawing. Fit overview
  // still gives the wider view, and the person can pan within the frame.
  const fit = Math.max(0.01, Math.min(1, (viewWidth - 16) / layout.width, (MAX_VIEW_HEIGHT - 16) / layout.height));
  const startScale = viewWidth <= NARROW_FRAME ? Math.max(fit, MIN_READABLE_SCALE) : fit;
  const viewHeight = Math.round(Math.max(MIN_VIEW_HEIGHT, Math.min(MAX_VIEW_HEIGHT, layout.height * startScale + 16)));

  const atScale = (scale: number) => zoomIdentity.translate(8, Math.max(8, (viewHeight - layout.height * scale) / 2)).scale(scale);

  // The diagram's shape: the view is fitted again only when this or the frame's size
  // changes, never when only the numbers do (another head or token, the attention
  // arriving), so a person who has zoomed in stays where they are.
  const shape = `${layout.width}x${layout.height}`;

  // Zoom and pan, set on the group itself so React does not redraw the diagram for it.
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const behaviour = zoom<SVGSVGElement, unknown>()
      .scaleExtent([Math.min(fit, 0.1), 3])
      .extent([
        [0, 0],
        [viewWidth, viewHeight],
      ])
      // A plain scroll scrolls the page; Ctrl or ⌘ with it (or a pinch) zooms. On a touch
      // screen one finger scrolls the page (with `touch-action: pan-y`) and two pan and
      // pinch the diagram. An event with no window (a synthetic one) cannot start a drag.
      .filter((event: UIEvent) => {
        if (event.type === "wheel") return (event as WheelEvent).ctrlKey || (event as WheelEvent).metaKey;
        if (event.type.startsWith("touch")) return (event as TouchEvent).touches.length >= 2;
        return event.type !== "dblclick" && !(event as MouseEvent).button && event.view !== null;
      })
      .on("zoom", (event: { transform: ZoomTransform }) => {
        transformRef.current = event.transform;
        groupRef.current?.setAttribute("transform", event.transform.toString());
      });
    zoomRef.current = behaviour;
    const selection = select(svg);
    selection.call(behaviour);
    selection.call(behaviour.transform, atScale(startScale));
    return () => {
      selection.on(".zoom", null);
    };
    // `atScale` reads only the diagram's height and the frame's dimensions.
  }, [viewWidth, viewHeight, shape, fit, startScale]);

  const zoomBy = (factor: number) => {
    const svg = svgRef.current;
    if (svg && zoomRef.current) select(svg).call(zoomRef.current.scaleBy, factor);
  };
  const zoomFit = () => {
    const svg = svgRef.current;
    if (svg && zoomRef.current) select(svg).call(zoomRef.current.transform, atScale(fit));
  };

  /** Pan so `node` is in view, if it is not. */
  const reveal = useCallback((node: FlowNode) => {
    const svg = svgRef.current;
    const behaviour = zoomRef.current;
    if (!svg || !behaviour) return;
    const t = transformRef.current;
    const x = t.applyX(node.x);
    const y = t.applyY(node.y);
    const halfWidth = node.w * t.k / 2;
    const halfHeight = node.h * t.k / 2;
    if (x - halfWidth < 0 || x + halfWidth > viewWidth || y - halfHeight < 0 || y + halfHeight > viewHeight) {
      select(svg).call(behaviour.translateTo, node.x, node.y);
    }
  }, [viewHeight, viewWidth]);

  // What the active part is joined to: lit, while the rest fades.
  const lit = useMemo(() => {
    if (!active) return null;
    const ids = new Set([active]);
    for (const link of links) {
      if (link.source === active) ids.add(link.target);
      if (link.target === active) ids.add(link.source);
    }
    // A head is fed through the dots of its block: light the tokens behind them too.
    for (const id of [...ids]) {
      const dot = /^dot-\d+-(\d+)$/.exec(id);
      if (dot) ids.add(`token-${dot[1]}`);
    }
    return ids;
  }, [active, links]);

  // The lit links are drawn again on top, so the rest need not change.
  const litLinks = useMemo(() => (active ? links.filter((link) => link.source === active || link.target === active) : []), [active, links]);

  const byId = useMemo(() => new Map(nodes.map((node) => [node.id, node])), [nodes]);
  const onFocusPart = useCallback((id: string) => {
    setFocusId(id);
    const node = byId.get(id);
    if (node) reveal(node);
  }, [byId, reveal]);
  const tabbable = focusId && byId.has(focusId) ? focusId : (nodes.find((node) => node.step === currentStep && (node.head === null || node.head === head))?.id ?? nodes[0]?.id);

  const move = (from: FlowNode, key: string): FlowNode | undefined => {
    const index = nodes.indexOf(from);
    if (key === "ArrowRight") return nodes[index + 1];
    if (key === "ArrowLeft") return nodes[index - 1];
    if (key === "Home") return nodes[0];
    if (key === "End") return nodes[nodes.length - 1];
    const column = nodes.filter((node) => node.column === from.column).sort((a, b) => a.y - b.y);
    const at = column.indexOf(from);
    if (key === "ArrowDown") return column[at + 1];
    if (key === "ArrowUp") return column[at - 1];
    return undefined;
  };

  const handleKey = (event: KeyboardEvent<SVGGElement>, node: FlowNode) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      latest.current.onChoose(node);
      return;
    }
    if (event.key === "+" || event.key === "=") {
      event.preventDefault();
      zoomBy(1.25);
      return;
    }
    if (event.key === "-") {
      event.preventDefault();
      zoomBy(0.8);
      return;
    }
    const next = move(node, event.key);
    if (!next && !event.key.startsWith("Arrow")) return;
    event.preventDefault();
    if (!next) return;
    const element = svgRef.current?.querySelector<SVGGElement>(`[data-node-id="${next.id}"]`);
    element?.focus();
  };

  // Handed to every part through stable functions, so a part redraws only when its own props change.
  const latest = useRef({ handleKey, onChoose });
  latest.current = { handleKey, onChoose };
  const onKeyDown = useCallback((event: KeyboardEvent<SVGGElement>, node: FlowNode) => latest.current.handleKey(event, node), []);
  const choose = useCallback((node: FlowNode) => latest.current.onChoose(node), []);

  const activeNode = active ? byId.get(active) : undefined;
  const animate = !still;

  return (
    <div className="flow">
      <div className="flow__toolbar">
        <span className="flow__keys" id={keysId}>
          Drag to pan (two fingers on a touch screen). Ctrl or ⌘ and scroll, or pinch, to zoom. Use the arrow keys to move between parts, Enter to open one, and + or − to zoom.
        </span>
        <span className="flow__buttons">
          <button type="button" className="button button--small" data-no-explain="view" onClick={() => zoomBy(1.25)}>
            Zoom in
          </button>
          <button type="button" className="button button--small" data-no-explain="view" onClick={() => zoomBy(0.8)}>
            Zoom out
          </button>
          <button type="button" className="button button--small" data-no-explain="view" onClick={zoomFit}>
            Fit overview
          </button>
          {still ? null : (
            <button type="button" className="button button--small" data-no-explain="view" onClick={() => setPlay((value) => value + 1)}>
              Play again
            </button>
          )}
        </span>
      </div>
      {/* The diagram scrolls and zooms inside this frame; the page never scrolls sideways. */}
      <div className="flow__frame-box" ref={frameRef} data-own-arrows="">
        <svg
          ref={svgRef}
          className={`flow__svg${animate ? " flow__svg--play" : ""}${lit ? " flow__svg--focusing" : ""}`}
          width={viewWidth}
          height={viewHeight}
          // However many blocks, the whole draw-in takes about as long: each stage's beat is shorter in a deep model.
          style={{ "--flow-beat": `${Math.min(120, Math.round(DRAW_IN_MS / Math.max(1, ...nodes.map((node) => node.order))))}ms` } as CSSProperties}
          role="group"
          aria-label="Flow of the forward pass: every part of the model, from the tokens to the next-token probabilities"
          aria-describedby={`${keysId} ${readoutId}`}
        >
          {/* The zoom's transform is on this group, which is never remounted; "Play again"
              remounts only the drawing inside it. */}
          <g ref={groupRef} transform={transformRef.current.toString()}>
          <g key={play}>
            {nodes
              .filter((node) => node.kind === "block")
              .map((node) => (
                <FlowPart
                  key={node.id}
                  node={node}
                  tabbable={tabbable === node.id}
                  current={node.step === currentStep}
                  lit={lit?.has(node.id) ?? false}
                  onActivate={setActive}
                  onFocusPart={onFocusPart}
                  onChoose={choose}
                  onKeyDown={onKeyDown}
                />
              ))}
            <Links links={links} />
            <Dots links={links} />
            {litLinks.length > 0 ? (
              <g className="flow__lit" aria-hidden="true">
                {litLinks.map((link) => (
                  <path
                    key={link.id}
                    className={`flow__link flow__link--lit flow__link--${link.kind}${link.weight === null ? " flow__link--unweighted" : ""}`}
                    d={pathOf(link)}
                    strokeWidth={Math.max(link.width, 1.5)}
                    pathLength={1}
                  />
                ))}
              </g>
            ) : null}
            {nodes
              .filter((node) => node.kind !== "block")
              .map((node) => (
                <FlowPart
                  key={node.id}
                  node={node}
                  tabbable={tabbable === node.id}
                  current={node.step === currentStep && (node.head === null || node.head === head) && node.kind !== "token"}
                  lit={lit?.has(node.id) ?? false}
                  onActivate={setActive}
                  onFocusPart={onFocusPart}
                  onChoose={choose}
                  onKeyDown={onKeyDown}
                />
              ))}
          </g>
          </g>
        </svg>
      </div>
      {/* One line, always there, so the readout never moves what is under the pointer. */}
      <p className="flow__readout" id={readoutId} data-testid="flow-readout" aria-live="polite">
        {activeNode ? activeNode.detail : "Hover over or focus a part to see its numbers; choose it to open its step below."}
      </p>
    </div>
  );
}

interface FlowPartProps {
  node: FlowNode;
  tabbable: boolean;
  current: boolean;
  lit: boolean;
  onActivate: (id: string | null) => void;
  onFocusPart: (id: string) => void;
  onChoose: (node: FlowNode) => void;
  onKeyDown: (event: KeyboardEvent<SVGGElement>, node: FlowNode) => void;
}

const FlowPart = memo(function FlowPart({ node, tabbable, current, lit, onActivate, onFocusPart, onChoose, onKeyDown }: FlowPartProps) {
  const className = ["flow__node", `flow__node--${node.kind}`, current ? "flow__node--current" : "", lit ? "flow__node--lit" : ""].filter(Boolean).join(" ");
  return (
    <g
      className={className}
      transform={`translate(${node.x},${node.y})`}
      role="button"
      data-no-explain="navigation"
      tabIndex={tabbable ? 0 : -1}
      aria-label={node.detail}
      aria-current={current ? "step" : undefined}
      data-flow-node={node.kind}
      data-node-id={node.id}
      style={{ "--order": node.order } as CSSProperties}
      onPointerEnter={() => onActivate(node.id)}
      onPointerLeave={() => onActivate(null)}
      onFocus={() => {
        onActivate(node.id);
        onFocusPart(node.id);
      }}
      onBlur={() => onActivate(null)}
      onClick={() => onChoose(node)}
      onKeyDown={(event) => onKeyDown(event, node)}
    >
      <NodeShape node={node} />
    </g>
  );
});
