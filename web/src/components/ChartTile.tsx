/**
 * Small multiples that open in place. A long column of charts, each with paragraphs of
 * text, is a wall; a grid of closed tiles is a map. Each tile shows its title, its one
 * key number, one line on what is inside and, where there is one, a small picture of
 * the series. Opening a tile spans it across the whole grid, in place, with the full
 * chart and every word of its explanation; nothing is removed, it is one action away.
 *
 * A link into a tile (`#<tile id>`, or an id the tile lists in `anchors`, such as a
 * heading inside its chart) opens it and moves focus there before the browser paints.
 */

import { type ReactNode, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { useLocation } from "react-router";
import { formatValue, type Point } from "./chart";
import "./ChartTile.css";

/** The tiles, as a list named for what they hold. */
export function ChartTiles({ label, children }: { label: string; children: ReactNode }) {
  return <ul className="chart-tiles" aria-label={label}>{children}</ul>;
}

export interface ChartTileProps {
  /** The tile's address on the page: `#<id>` opens it. */
  id: string;
  title: string;
  /** The one number worth knowing before opening it, with its unit or step. */
  value: ReactNode;
  /** One line on what the opened tile holds. */
  summary: ReactNode;
  /** A small picture of the series (`Sparkline`), shown while the tile is closed. */
  picture?: ReactNode;
  /** Ids inside the opened tile that a link may name; naming one opens the tile. */
  anchors?: string[];
  /** The teaching text for the opened tile, drawn after the chart's own region. */
  explanation?: ReactNode;
  children: ReactNode;
}

export function ChartTile({ id, title, value, summary, picture, anchors = [], explanation, children }: ChartTileProps) {
  const location = useLocation();
  const target = location.hash.startsWith("#") ? decodeURIComponent(location.hash.slice(1)) : "";
  const named = target !== "" && (target === id || anchors.includes(target));
  const [open, setOpen] = useState(named);
  // A new address that names this tile opens it; one that names another leaves it as it is.
  const [seen, setSeen] = useState(location.hash);
  if (seen !== location.hash) {
    setSeen(location.hash);
    if (named && !open) setOpen(true);
  }
  // A link on this page to an address it already shows (closed since, say) changes no
  // address, so nothing above sees it: catch the click itself and open the tile.
  const names = [id, ...anchors].join(" ");
  const hash = useRef(location.hash);
  hash.current = location.hash;
  useEffect(() => {
    const wanted = new Set(names.split(" ").map((name) => `#${name}`));
    const onClick = (event: MouseEvent) => {
      if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const link = event.target instanceof Element ? event.target.closest("a[href^='#']") : null;
      const href = link?.getAttribute("href");
      if (href && wanted.has(href) && href === hash.current) setOpen(true);
    };
    document.addEventListener("click", onClick);
    return () => document.removeEventListener("click", onClick);
  }, [names]);
  const bodyId = useId();
  const toggleId = `${id}-toggle`;
  // Focus the place the link named once the tile is open, before paint, so the keyboard carries on from there.
  useLayoutEffect(() => {
    if (!open || !named) return;
    const element = document.getElementById(target === id ? toggleId : target);
    element?.focus({ preventScroll: true });
    element?.scrollIntoView?.({ block: "start" });
  }, [open, named, target, id, toggleId]);

  return <li className="chart-tile" data-open={open}>
    <section id={id} className="chart-tile__section" aria-label={title} data-open={open}>
      <h3 className="chart-tile__heading">
        <button type="button" id={toggleId} className="chart-tile__toggle" aria-expanded={open} aria-controls={bodyId}
          onClick={() => setOpen((was) => !was)}>
          <span className="chart-tile__title">{title}<span className="chart-tile__chevron" aria-hidden="true">{open ? "▴" : "▾"}</span></span>
          <span className="chart-tile__value">{value}</span>
          <span className="chart-tile__summary">{summary}</span>
        </button>
      </h3>
      {!open && picture ? <div className="chart-tile__picture">{picture}</div> : null}
      {open ? <div id={bodyId} className="chart-tile__body">{children}</div> : null}
    </section>
    {open && explanation ? <div className="chart-tile__explanation">{explanation}</div> : null}
  </li>;
}

/** The words for a sparkline: its first and last points. */
export function sparklineLabel(name: string, points: Point[], format: (value: number) => string = formatValue): string {
  const first = points[0];
  const last = points.at(-1);
  if (!first || !last) return name;
  return `${name}: ${format(first.y)} at step ${first.x}, ${format(last.y)} at step ${last.x}`;
}

const WIDTH = 160;
const HEIGHT = 36;

/**
 * A series as one line with no axes, for a closed tile: its shape only. The numbers
 * are in its name and in the full chart one action away. Plain SVG; the colour is the
 * series' slot in the full chart, so the two read as one measure.
 */
export function Sparkline({ name, points, colour, format }: { name: string; points: Point[]; colour: number; format?: (value: number) => string }) {
  const finite = points.filter((point) => Number.isFinite(point.y));
  if (finite.length < 2) return null;
  const xs = finite.map((point) => point.x);
  const ys = finite.map((point) => point.y);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const sx = (x: number) => (x1 === x0 ? WIDTH / 2 : ((x - x0) / (x1 - x0)) * (WIDTH - 4) + 2);
  const sy = (y: number) => (y1 === y0 ? HEIGHT / 2 : HEIGHT - 2 - ((y - y0) / (y1 - y0)) * (HEIGHT - 4));
  const path = finite.map((point) => `${sx(point.x).toFixed(1)},${sy(point.y).toFixed(1)}`).join(" ");
  const last = finite.at(-1)!;
  return <svg className="sparkline" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" role="img"
    aria-label={sparklineLabel(name, finite, format)} style={{ ["--sparkline-colour" as string]: `var(--series-${colour})` }}>
    <polyline className="sparkline__line" points={path} vectorEffect="non-scaling-stroke" />
    <circle className="sparkline__end" cx={sx(last.x)} cy={sy(last.y)} r={2.5} />
  </svg>;
}
