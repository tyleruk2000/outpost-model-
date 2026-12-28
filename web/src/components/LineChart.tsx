/**
 * A line chart drawn as plain SVG from the data it is given.
 *
 * - Its width follows its container; long series are thinned for drawing only, so
 *   thousands of steps stay quick to draw, while the readout uses every point.
 * - Pointing, tapping, or focusing it and using the arrow keys (Home and End for the ends,
 *   Page Up and Page Down for big jumps), reads out the exact values at one x.
 * - Under it, each series' latest value in words: the chart's text alternative.
 * - Series take the categorical colours in order (`--series-1`, `--series-2` …);
 *   `colour` picks a slot instead, so related lines can share one. `dash` draws a
 *   series dashed, in its line and its legend swatch, so many series can be told
 *   apart without relying on colour alone.
 */

import { type KeyboardEvent, type PointerEvent, useId, useMemo, useState } from "react";
import { downsample, formatValue, logTicks, nearestIndex, niceTicks, type Point } from "./chart";
import { useWidth } from "./useWidth";
import "./Chart.css";

export interface ChartSeries {
  name: string;
  points: Point[];
  /** Draw a dot at each point too (for sparse series, such as evaluations). */
  dots?: boolean;
  /** False shows separate observations without a line across unmeasured intervals. */
  connect?: boolean;
  /** Which `--series-N` colour to use, 1 to 8; by default the series' place in the list. */
  colour?: number;
  /** A thinner, fainter line, for a noisy series drawn under a steadier one. */
  faint?: boolean;
  /** An SVG `stroke-dasharray` ("6 3"), to tell series apart by more than colour. */
  dash?: string;
}

export interface ChartMarker {
  x: number;
  label: string;
}

export interface ChartReference {
  y: number;
  label: string;
}

export interface LineChartProps {
  series: ChartSeries[];
  xLabel: string;
  yLabel: string;
  logX?: boolean;
  logY?: boolean;
  /** Vertical lines at these x values (checkpoints, evaluations). */
  markers?: ChartMarker[];
  /** Saved selections get their own style and can be read even between data points. */
  selectedMarkers?: ChartMarker[] | undefined;
  /** Write the markers' labels on the chart (when there are few); the readout names them either way. */
  labelMarkers?: boolean;
  /** Horizontal dashed lines at these y values, labelled (a baseline, a limit). */
  references?: ChartReference[];
  /**
   * Where the references' labels go. By default (true) they sit in a gutter to the right
   * of the plot, beside the end of each line, so they never cover the data: the gutter is
   * as wide as the longest label needs, up to about a fifth of the chart, and a longer
   * label wraps onto more lines. Labels that would overlap are moved apart. False writes
   * them on the plot, at the left under each line.
   */
  referenceLabelsAside?: boolean;
  height?: number;
  formatX?: (value: number) => string;
  formatY?: (value: number) => string;
  /** An optional display format for a selected point without changing the axis ticks. */
  formatReading?: (value: number) => string;
  /** Make ordinary marker positions available to the pointer and keyboard. */
  readMarkers?: boolean;
  /** For a fixed event coordinate, leave out samples recorded at other positions. */
  exactReadout?: boolean;
  /** The x value selected by pointer press or keyboard, retained when hovering over another point. */
  onReadX?: (value: number) => void;
  /** When a table or another control owns the choice, start chart navigation from that reading. */
  selectedX?: number | undefined;
  /** What the chart says when it has nothing to draw. */
  emptyText?: string;
}

const MARGIN = { top: 12, right: 16, bottom: 34, left: 52 };
/** A dot's radius where a series' points are far apart. At 2.5, less the outline that sets it
    off the panel, a chart of a few repetitions (Inside a reply's batch sizes, 28 December 2026)
    showed dots hard to find. */
export const DOT_RADIUS = 4;
/** A dot's radius where they are close: a loss curve's hundreds of dots at 4 would run together. */
export const DENSE_DOT_RADIUS = 2.5;
/**
 * The radius for a series of `count` drawn points across `plotWidth` pixels: the large dot only
 * where the points are on average at least four of its radii apart.
 */
export function dotRadius(count: number, plotWidth: number): number {
  return count <= 1 || plotWidth / (count - 1) >= 4 * DOT_RADIUS ? DOT_RADIUS : DENSE_DOT_RADIUS;
}
/** The height of one line of a label in the gutter, in pixels: the least distance between two labels. */
const ASIDE_SPACING = 12;
/**
 * The width of one character of a gutter label, in pixels. The labels are set in the
 * monospaced face at `--text-xs` (11 px), whose characters are about 0.6 em wide, so a
 * label's width follows from its length without measuring it in the browser.
 */
const ASIDE_CHAR = 7;
/** Space between the plot and the gutter's text, in pixels. */
const ASIDE_GAP = 6;
/** The gutter's least and greatest share of the chart's width. */
const ASIDE_MIN = 48;
const ASIDE_SHARE = 0.22;

/** `label` broken at spaces into lines of at most `chars` characters (a longer word keeps its own line). */
export function wrapLabel(label: string, chars: number): string[] {
  const lines: string[] = [];
  let line = "";
  for (const word of label.split(/\s+/).filter(Boolean)) {
    if (line && line.length + 1 + word.length > chars) {
      lines.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) lines.push(line);
  return lines;
}

/** The gutter's width for these labels on a chart `width` pixels wide, and the characters per line it holds. */
export function asideGutter(labels: string[], width: number): { gutter: number; chars: number } {
  if (labels.length === 0) return { gutter: 0, chars: 0 };
  const longest = Math.max(...labels.map(label => label.length));
  const limit = Math.max(ASIDE_MIN, Math.floor(width * ASIDE_SHARE));
  const longestWord = Math.max(...labels.flatMap(label => label.split(/\s+/).map(word => word.length)));
  const chars = Math.max(longestWord, Math.min(longest, Math.floor((limit - ASIDE_GAP) / ASIDE_CHAR)));
  return { gutter: ASIDE_GAP + chars * ASIDE_CHAR, chars };
}

/**
 * The y of each label in the gutter: at its line, moved down where it would overlap the
 * one above. `lines` gives each label's number of lines (one when left out).
 */
export function asideLabelYs(ys: number[], lines: number[] = []): number[] {
  const order = ys.map((y, index) => ({ y, index })).sort((a, b) => a.y - b.y);
  const placed = new Array<number>(ys.length);
  let last = Number.NEGATIVE_INFINITY;
  let lastLines = 1;
  for (const { y, index } of order) {
    const at = Math.max(y, last + ASIDE_SPACING * lastLines);
    placed[index] = at;
    last = at;
    lastLines = lines[index] ?? 1;
  }
  return placed;
}
const DEFAULT_WIDTH = 640;
/** Marker labels are drawn only when there are this few; otherwise the readout names them. */
const MAX_MARKER_LABELS = 6;
const NO_MARKERS: ChartMarker[] = [];
const integers = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

function defaultFormatX(value: number): string {
  return Number.isInteger(value) ? integers.format(value) : formatValue(value);
}

/** Every x value of every series, sorted, each once: the places the cursor can stop. */
function allXs(series: ChartSeries[], markers: ChartMarker[]): number[] {
  let xs = [...new Set(markers.map(marker => marker.x))].sort((a, b) => a - b);
  // Each series is sorted by x, so merging them one by one keeps the result sorted
  // in linear time: this runs on every redraw of a live chart.
  for (const one of series) {
    const merged: number[] = [];
    let i = 0;
    let j = 0;
    const points = one.points;
    while (i < xs.length || j < points.length) {
      const a = i < xs.length ? (xs[i] as number) : Number.POSITIVE_INFINITY;
      const b = j < points.length ? (points[j] as Point).x : Number.POSITIVE_INFINITY;
      const next = Math.min(a, b);
      if (a === next) i++;
      if (b === next) j++;
      if (merged[merged.length - 1] !== next) merged.push(next);
    }
    xs = merged;
  }
  return xs;
}

function extent(values: number[]): [number, number] {
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value < low) low = value;
    if (value > high) high = value;
  }
  return [low, high];
}

export function LineChart({
  series,
  xLabel,
  yLabel,
  logX = false,
  logY = false,
  markers: allMarkers = [],
  selectedMarkers = NO_MARKERS,
  labelMarkers = true,
  references = [],
  referenceLabelsAside = true,
  height = 220,
  formatX = defaultFormatX,
  formatY = formatValue,
  formatReading = formatY,
  readMarkers = false,
  exactReadout = false,
  onReadX,
  selectedX,
  emptyText = "No points yet.",
}: LineChartProps) {
  const [frameRef, width] = useWidth(DEFAULT_WIDTH);
  const [pointed, setCursor] = useState<number | null>(null);
  const cursor = pointed ?? selectedX ?? null;
  const controlledSelection = selectedX !== undefined && onReadX !== undefined;
  const titleId = useId();
  const asideReferences = referenceLabelsAside ? references.filter((reference) => !logY || reference.y > 0) : [];
  const aside = asideGutter(asideReferences.map((reference) => reference.label), width);
  const right = MARGIN.right + aside.gutter;
  // Marker labels sit in a band above the plot, one row per saved selection, so no line
  // of the plot (a reference at the top, say) runs through them.
  const markerLabelRows = selectedMarkers.length > 0 ? selectedMarkers.length
    : labelMarkers && allMarkers.length > 0 && allMarkers.length <= MAX_MARKER_LABELS ? 1 : 0;
  const top = MARGIN.top + markerLabelRows * ASIDE_SPACING;
  const plotWidth = Math.max(40, width - MARGIN.left - right);
  const plotHeight = Math.max(40, height - top - MARGIN.bottom);
  const name = `${yLabel} against ${xLabel.toLowerCase()}`;

  // A log y-axis changes what can be drawn, while the readout keeps measured values.
  const readable = useMemo(
    () => logX ? series.map(one => ({ ...one, points: one.points.filter(point => point.x > 0) })) : series,
    [series, logX],
  );
  const shown = useMemo(
    () => logY ? readable.map(one => ({ ...one, points: one.points.filter(point => point.y > 0) })) : readable,
    [readable, logY],
  );
  const markers = useMemo(() => logX ? allMarkers.filter(marker => marker.x > 0) : allMarkers, [allMarkers, logX]);
  const selected = useMemo(() => logX ? selectedMarkers.filter(marker => marker.x > 0) : selectedMarkers, [selectedMarkers, logX]);
  const xs = useMemo(() => allXs(readable, readMarkers ? [...markers, ...selected] : selected), [readable, markers, selected, readMarkers]);

  const scales = useMemo(() => {
    const [x0, x1] = extent([...xs, ...markers.map((marker) => marker.x)]);
    const ys: number[] = [];
    for (const one of shown) for (const point of one.points) ys.push(point.y);
    for (const reference of references) if (!logY || reference.y > 0) ys.push(reference.y);
    let [y0, y1] = extent(ys);
    if (!Number.isFinite(x0)) return null;
    if (!Number.isFinite(y0)) [y0, y1] = logY ? [1, 10] : [0, 1];
    // A little room above and below, so lines do not run along the frame.
    if (logY) {
      const pad = y1 > y0 ? (y1 / y0) ** 0.05 : 2;
      y0 /= pad;
      y1 *= pad;
    } else {
      const pad = y1 > y0 ? (y1 - y0) * 0.06 : Math.abs(y0) * 0.1 || 1;
      y0 -= pad;
      y1 += pad;
    }
    const [xa, xb] = x1 > x0 ? [x0, x1] : logX ? [x0 / 2, x0 * 2] : [x0 - 1, x0 + 1];
    const toX = logX
      ? (x: number) => Math.log(x / xa) / Math.log(xb / xa) * plotWidth
      : (x: number) => ((x - xa) / (xb - xa)) * plotWidth;
    const toY = logY
      ? (y: number) => plotHeight - ((Math.log(y) - Math.log(y0)) / (Math.log(y1) - Math.log(y0))) * plotHeight
      : (y: number) => plotHeight - ((y - y0) / (y1 - y0)) * plotHeight;
    const fromX = (px: number) => logX ? xa * (xb / xa) ** (px / plotWidth) : xa + (px / plotWidth) * (xb - xa);
    const xTicks = logX ? logTicks(xa, xb) : niceTicks(xa, xb, Math.max(2, Math.floor(plotWidth / 90)));
    const yTicks = logY ? logTicks(y0, y1) : niceTicks(y0, y1, Math.max(2, Math.floor(plotHeight / 45)));
    return { toX, toY, fromX, xTicks, yTicks };
  }, [xs, shown, markers, references, logX, logY, plotWidth, plotHeight]);

  // Thinned to about two points per pixel column: no more can be seen.
  const drawn = useMemo(
    () => shown.map((one) => ({ ...one, points: downsample(one.points, Math.ceil(plotWidth / 2)) })),
    [shown, plotWidth],
  );

  if (!scales) {
    return (
      <figure className="chart">
        <p className="chart__empty">{emptyText}</p>
      </figure>
    );
  }
  const { toX, toY, fromX, xTicks, yTicks } = scales;
  const colourOf = (one: ChartSeries, index: number) => `var(--series-${one.colour ?? index + 1})`;

  const nearestAt = (x: number) =>
    readable.map((one) => {
      const index = nearestIndex(one.points, x);
      return index === -1 ? null : (one.points[index] as Point);
    });

  const moveTo = (index: number, select = true) => {
    if (xs.length === 0) return;
    const next = xs[Math.max(0, Math.min(xs.length - 1, index))] as number;
    setCursor(select && controlledSelection ? null : next);
    if (select) onReadX?.(next);
  };

  const onKeyDown = (event: KeyboardEvent) => {
    const origin = controlledSelection ? selectedX : cursor;
    const current = origin === null ? xs.length - 1 : nearestIndex(xs.map((x) => ({ x })), origin);
    const jump = Math.max(1, Math.round(xs.length / 10));
    const moves: Record<string, number> = {
      ArrowLeft: current - 1,
      ArrowRight: current + 1,
      ArrowDown: current - 1,
      ArrowUp: current + 1,
      PageDown: current - jump,
      PageUp: current + jump,
      Home: 0,
      End: xs.length - 1,
    };
    const next = moves[event.key];
    if (next === undefined) return;
    event.preventDefault();
    moveTo(next);
  };

  const onPointerMove = (event: PointerEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const scale = box.width > 0 ? plotWidth / box.width : 1;
    const x = fromX((event.clientX - box.left) * scale);
    const index = nearestIndex(
      xs.map((value) => ({ x: value })),
      x,
    );
    if (index !== -1) moveTo(index, event.type === "pointerdown");
  };

  let readout = "";
  const cursorPoints = cursor === null ? [] : nearestAt(cursor).map(point => exactReadout && point?.x !== cursor ? null : point);
  if (cursor !== null) {
    const parts = readable.flatMap((one, index) => {
      const point = cursorPoints[index];
      if (!point) return [];
      const where = point.x === cursor ? "" : ` at ${xLabel.toLowerCase()} ${formatX(point.x)}`;
      const scale = logY && point.y <= 0 ? " (cannot be plotted on a log scale)" : "";
      return [`${one.name} ${formatReading(point.y)}${where}${scale}`];
    });
    const saved = selected.filter((marker) => marker.x === cursor).map((marker) => marker.label);
    const here = markers.filter((marker) => marker.x === cursor).map((marker) => marker.label);
    const where = `${xLabel} ${formatX(cursor)}`;
    if (saved.length) {
      const detail = cursorPoints.some(point => point?.x === cursor)
        ? parts.join(", ")
        : `No measurement at this step.${parts.length ? ` Nearby: ${parts.join(", ")}` : ""}`;
      readout = `${where}: ${saved.join(", ")}. ${detail}`;
    } else if (exactReadout && !parts.length) {
      readout = `${where}: No measurement at this step.${here.length ? ` ${here.join(", ")}.` : ""}`;
    } else {
      readout = `${where}: ${parts.join(", ")}${here.length ? `; ${here.join(", ")}` : ""}`;
    }
  }

  const path = (points: Point[]) =>
    points.map((point, index) => `${index === 0 ? "M" : "L"}${toX(point.x).toFixed(1)},${toY(point.y).toFixed(1)}`).join("");

  return (
    <figure className="chart" aria-labelledby={titleId}>
      <div
        className="chart__plot"
        ref={frameRef}
        role="group"
        aria-label={`${name}: use the arrow keys to read the values`}
        tabIndex={0}
        onKeyDown={onKeyDown}
        onFocus={() => {
          if (cursor === null) moveTo(xs.length - 1);
        }}
        onBlur={() => setCursor(null)}
      >
        <svg className="chart__svg" width={width} height={height} role="img" aria-label={name}>
          <title id={titleId}>{name}</title>
          <g transform={`translate(${MARGIN.left},${top})`}>
            {yTicks.map((tick) => (
              <g key={`y${tick}`} className="chart__tick chart__tick--y" transform={`translate(0,${toY(tick).toFixed(1)})`}>
                <line className="chart__grid" x1={0} x2={plotWidth} />
                <text x={-6} dy="0.32em" textAnchor="end">
                  {formatY(tick)}
                </text>
              </g>
            ))}
            {xTicks.map((tick) => (
              <g key={`x${tick}`} className="chart__tick chart__tick--x" transform={`translate(${toX(tick).toFixed(1)},${plotHeight})`}>
                <line className="chart__axis" y1={0} y2={4} />
                <text y={16} textAnchor="middle">
                  {formatX(tick)}
                </text>
              </g>
            ))}
            <line className="chart__axis" x1={0} x2={plotWidth} y1={plotHeight} y2={plotHeight} />
            <text className="chart__label" x={plotWidth} y={plotHeight + 30} textAnchor="end">
              {xLabel}
            </text>
            {[...markers.filter(marker => !selected.some(save => save.x === marker.x)), ...selected].map((marker) => {
              const index = selected.indexOf(marker);
              const saved = index !== -1;
              const right = toX(marker.x) > plotWidth * 0.75;
              return <g key={`m${marker.x}${marker.label}`} className={`chart__marker${saved ? " chart__marker--selected" : ""}`}
                transform={`translate(${toX(marker.x).toFixed(1)},0)`}>
                <title>{`${marker.label}, ${xLabel.toLowerCase()} ${formatX(marker.x)}`}</title>
                <line y1={0} y2={plotHeight} />
                {saved || (labelMarkers && markers.length <= MAX_MARKER_LABELS) ? (
                  // Labels near the right edge run leftwards, so they are not cut off.
                  <text x={right ? -3 : 3} y={-3 - Math.max(0, index) * ASIDE_SPACING} textAnchor={right ? "end" : "start"}>
                    {marker.label}
                  </text>
                ) : null}
              </g>;
            })}
            {references
              .filter((reference) => !logY || reference.y > 0)
              .map((reference) => (
                <g key={`r${reference.y}`} className="chart__reference" transform={`translate(0,${toY(reference.y).toFixed(1)})`}>
                  <line x1={0} x2={plotWidth} />
                  {/* At the left, under the line: marker labels run along the top. */}
                  {referenceLabelsAside ? null : (
                    <text x={4} y={12}>
                      {reference.label}
                    </text>
                  )}
                </g>
              ))}
            {drawn.map((one, index) => (
              <g key={one.name}>
                {one.connect !== false && <path
                  className={`chart__line${one.faint ? " chart__line--faint" : ""}`}
                  data-series={one.name}
                  d={path(one.points)}
                  strokeDasharray={one.dash}
                  style={{ stroke: colourOf(one, index) }}
                />}
                {/* A line needs two points: a series' only point is drawn as a dot. Two
                    points can share an x (two readings at one step), so keys use the index. */}
                {one.dots || one.points.length === 1
                  ? one.points.map((point, at) => (
                      <circle
                        key={at}
                        className="chart__dot"
                        cx={toX(point.x).toFixed(1)}
                        cy={toY(point.y).toFixed(1)}
                        r={dotRadius(one.points.length, plotWidth)}
                        style={{ fill: colourOf(one, index) }}
                      />
                    ))
                  : null}
              </g>
            ))}
            {asideReferences.length > 0
              ? (() => {
                  const wrapped = asideReferences.map((reference) => wrapLabel(reference.label, aside.chars));
                  const ys = asideLabelYs(asideReferences.map((reference) => toY(reference.y)), wrapped.map((lines) => lines.length));
                  return asideReferences.map((reference, index) => {
                    const lines = wrapped[index] ?? [reference.label];
                    const x = plotWidth + ASIDE_GAP;
                    return (
                      <text key={`a${reference.y}`} className="chart__reference-aside" x={x} y={(ys[index] ?? 0).toFixed(1)} dominantBaseline="middle">
                        {lines.length === 1
                          ? reference.label
                          : lines.map((line, at) => (
                              // A trailing space keeps the label's text whole for anything that reads it.
                              <tspan key={at} x={x} dy={at === 0 ? 0 : ASIDE_SPACING}>{at < lines.length - 1 ? `${line} ` : line}</tspan>
                            ))}
                      </text>
                    );
                  });
                })()
              : null}
            {cursor !== null ? (
              <g className="chart__cursor">
                <line x1={toX(cursor)} x2={toX(cursor)} y1={0} y2={plotHeight} />
                {cursorPoints.map((point, index) =>
                  point && (!logY || point.y > 0) ? (
                    <circle
                      key={(shown[index] as ChartSeries).name}
                      cx={toX(point.x)}
                      cy={toY(point.y)}
                      r={4}
                      style={{ stroke: colourOf(shown[index] as ChartSeries, index) }}
                    />
                  ) : null,
                )}
              </g>
            ) : null}
            <rect
              className="chart__overlay"
              width={plotWidth}
              height={plotHeight}
              onPointerMove={onPointerMove}
              onPointerDown={onPointerMove}
              onPointerLeave={(event) => {
                if (event.pointerType !== "touch") setCursor(null);
              }}
              onPointerCancel={() => setCursor(null)}
            />
          </g>
        </svg>
      </div>
      <p className="chart__readout" data-testid="chart-readout" aria-live="polite">
        {readout}
      </p>
      <figcaption className="chart__caption">
        <span className="chart__y-label">{yLabel}</span>
        <ul className="chart__legend" aria-label="Latest values">
          {readable.map((one, index) => {
            const last = one.points[one.points.length - 1];
            return (
              <li key={one.name} className="chart__legend-item">
                {one.dash ? (
                  <svg className="chart__swatch chart__swatch--dashed" aria-hidden="true">
                    <line x1="0" x2="100%" y1="50%" y2="50%" strokeDasharray={one.dash} style={{ stroke: colourOf(one, index) }} />
                  </svg>
                ) : (
                  <span className="chart__swatch" aria-hidden="true" style={{ background: colourOf(one, index) }} />
                )}
                {last ? (
                  <>
                    {one.name} <span className="num">{formatY(last.y)}</span> at {xLabel.toLowerCase()} {formatX(last.x)}
                    {logY && last.y <= 0 ? " (cannot be plotted on a log scale)" : ""}
                  </>
                ) : (
                  <>{one.name}: none yet</>
                )}
              </li>
            );
          })}
        </ul>
      </figcaption>
    </figure>
  );
}
