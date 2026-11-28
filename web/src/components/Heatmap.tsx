/**
 * A grid of numbers drawn as colours: attention patterns, embedding vectors.
 *
 * - Drawn on a canvas at one pixel per cell and scaled up without smoothing, so a
 *   256 × 256 attention map (65,536 cells) paints in a few milliseconds and hovering
 *   it costs nothing: the cell under the pointer is worked out, not looked up.
 * - Colours are the heat-scale tokens (`--heat-0` … `--heat-8`, or the diverging
 *   `--diverge-*` steps for signed values), read from the page's computed styles and
 *   read again when the theme changes.
 * - Hovering reports the cell (`onHover`) and reads it out; clicking, or focusing the
 *   map and moving with the arrow keys and pressing Enter, chooses one (`onSelect`).
 * - Under it: a legend for the scale, and in words the strongest cells: the map's
 *   text alternative.
 */

import { type KeyboardEvent, type MouseEvent, type PointerEvent, type ReactNode, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { formatValue } from "./chart";
import "./Heatmap.css";

export type HeatScale = "sequential" | "diverging";

export interface HeatCell {
  row: number;
  col: number;
  value: number;
}

export interface HeatmapProps {
  /** rows × columns. */
  values: number[][];
  rowLabels?: string[];
  colLabels?: string[];
  /** Sequential (0 up, one hue) by default; diverging for signed values (blue below 0, red above). */
  scale?: HeatScale;
  /** The values at the two ends of the scale: by default 0 (or the least) to the most, or ± the largest size. */
  domain?: [number, number];
  onHover?: (cell: HeatCell | null) => void;
  onSelect?: (cell: HeatCell) => void;
  /** A row and/or column to mark (the chosen token, the hovered component). */
  selected?: { row?: number; col?: number };
  /** What the map shows, for screen readers and the readout. */
  label: string;
  /** Each row's height in pixels; by default cells are square. */
  rowHeight?: number;
  /** The largest a square cell may be drawn, in pixels. */
  maxCell?: number;
  /** How many of the strongest cells to name in words (0 for none). */
  strongest?: number;
  formatValue?: (value: number) => string;
  /** Shown beside the legend. */
  note?: ReactNode;
  /** Draw the labels beside the map when there are few enough (on by default); the readout uses them either way. */
  drawLabels?: boolean;
  /** Leave out the legend and keep the readout for screen readers only, for maps stacked under one legend. */
  compact?: boolean;
}

const STEPS = 9;
const SEQUENTIAL = Array.from({ length: STEPS }, (_, step) => `--heat-${step}`);
const DIVERGING = ["--diverge-neg-4", "--diverge-neg-3", "--diverge-neg-2", "--diverge-neg-1", "--diverge-mid", "--diverge-pos-1", "--diverge-pos-2", "--diverge-pos-3", "--diverge-pos-4"];
/** Labels are drawn beside the map only when there are this few; the readout names every cell. */
const MAX_LABELS = 40;
/** The tallest a square-celled map is drawn, in pixels, so a long prompt's map fits on the screen. */
const MAX_SIDE = 560;

/** Changes whenever the page's theme may have: a picked theme, or the system's setting. */
export function useThemeVersion(): number {
  const [version, setVersion] = useState(0);
  useEffect(() => {
    const bump = () => setVersion((value) => value + 1);
    const observer = typeof MutationObserver === "undefined" ? null : new MutationObserver(bump);
    observer?.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const media = typeof window.matchMedia === "function" ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    media?.addEventListener("change", bump);
    return () => {
      observer?.disconnect();
      media?.removeEventListener("change", bump);
    };
  }, []);
  return version;
}

/** The domain a scale uses when none is given. */
export function defaultDomain(values: number[][], scale: HeatScale): [number, number] {
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (const row of values) {
    for (const value of row) {
      if (value < low) low = value;
      if (value > high) high = value;
    }
  }
  if (!Number.isFinite(low)) return scale === "diverging" ? [-1, 1] : [0, 1];
  if (scale === "diverging") {
    const size = Math.max(Math.abs(low), Math.abs(high)) || 1;
    return [-size, size];
  }
  const start = Math.min(0, low);
  return [start, high > start ? high : start + 1];
}

/** Which of the nine colour steps `value` falls in, 0 to 8. */
export function stepOf(value: number, [low, high]: [number, number]): number {
  const t = (value - low) / (high - low);
  if (!Number.isFinite(t)) return 0;
  return Math.max(0, Math.min(STEPS - 1, Math.floor(t * STEPS)));
}

function cellName(row: number, col: number, rowLabels?: string[], colLabels?: string[]): string {
  const rowName = rowLabels?.[row] ?? `row ${row + 1}`;
  const colName = colLabels?.[col] ?? `column ${col + 1}`;
  return `${rowName} → ${colName}`;
}

export function Heatmap({
  values,
  rowLabels,
  colLabels,
  scale = "sequential",
  domain,
  onHover,
  onSelect,
  selected,
  label,
  rowHeight,
  maxCell = 28,
  strongest = 3,
  formatValue: format = formatValue,
  note,
  drawLabels = true,
  compact = false,
}: HeatmapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<HeatCell | null>(null);
  const [cursor, setCursor] = useState<{ row: number; col: number } | null>(null);
  const theme = useThemeVersion();
  const readoutId = useId();
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  const range = useMemo(() => domain ?? defaultDomain(values, scale), [domain, values, scale]);
  const names = scale === "diverging" ? DIVERGING : SEQUENTIAL;

  // Paint: every cell in the colour of its step, one fill colour at a time.
  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const styles = getComputedStyle(document.documentElement);
    const colours = names.map((name) => styles.getPropertyValue(name).trim());
    const byStep: number[][] = colours.map(() => []);
    values.forEach((row, r) => {
      row.forEach((value, c) => {
        (byStep[stepOf(value, range)] as number[]).push(r, c);
      });
    });
    context.clearRect(0, 0, cols, rows);
    byStep.forEach((cells, step) => {
      context.fillStyle = colours[step] ?? "";
      for (let i = 0; i < cells.length; i += 2) context.fillRect(cells[i + 1] as number, cells[i] as number, 1, 1);
    });
  }, [values, range, names, rows, cols, theme]);

  const cellAt = (event: MouseEvent<HTMLCanvasElement> | PointerEvent<HTMLCanvasElement>): HeatCell | null => {
    const box = event.currentTarget.getBoundingClientRect();
    if (box.width <= 0 || box.height <= 0) return null;
    const col = Math.floor(((event.clientX - box.left) / box.width) * cols);
    const row = Math.floor(((event.clientY - box.top) / box.height) * rows);
    if (row < 0 || row >= rows || col < 0 || col >= cols) return null;
    return { row, col, value: values[row]?.[col] ?? 0 };
  };

  const report = (cell: HeatCell | null) => {
    if (cell?.row === hover?.row && cell?.col === hover?.col) return;
    setHover(cell);
    onHover?.(cell);
  };

  const onKeyDown = (event: KeyboardEvent) => {
    const from = cursor ?? { row: selected?.row ?? 0, col: selected?.col ?? 0 };
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    if (event.key === "Enter" || event.key === " ") {
      if (!onSelect) return;
      event.preventDefault();
      onSelect({ ...from, value: values[from.row]?.[from.col] ?? 0 });
      return;
    }
    let next: { row: number; col: number } | null = null;
    const move = moves[event.key];
    if (move) next = { row: Math.max(0, Math.min(rows - 1, from.row + move[0])), col: Math.max(0, Math.min(cols - 1, from.col + move[1])) };
    if (event.key === "Home") next = { row: from.row, col: 0 };
    if (event.key === "End") next = { row: from.row, col: cols - 1 };
    if (!next) return;
    event.preventDefault();
    setCursor(next);
    report({ ...next, value: values[next.row]?.[next.col] ?? 0 });
  };

  const top = useMemo(() => {
    if (strongest <= 0) return [];
    const cells: HeatCell[] = [];
    values.forEach((row, r) => row.forEach((value, c) => cells.push({ row: r, col: c, value })));
    const size = (cell: HeatCell) => (scale === "diverging" ? Math.abs(cell.value) : cell.value);
    // Stable: equal values keep reading order.
    return cells.sort((a, b) => size(b) - size(a)).slice(0, strongest);
  }, [values, scale, strongest]);

  if (rows === 0 || cols === 0) return <p className="heatmap__empty">Nothing to show.</p>;

  const shown = hover ?? (cursor ? { ...cursor, value: values[cursor.row]?.[cursor.col] ?? 0 } : null);
  const readout = shown ? `${cellName(shown.row, shown.col, rowLabels, colLabels)}: ${format(shown.value)}` : "";
  const showRowLabels = drawLabels && rowLabels !== undefined && rows <= MAX_LABELS;
  const showColLabels = drawLabels && colLabels !== undefined && cols <= MAX_LABELS;
  // Square cells, no larger than `maxCell`, and the whole map no taller than `MAX_SIDE`.
  const side = Math.min(cols * maxCell, (MAX_SIDE * cols) / rows);
  const plotStyle = rowHeight ? { blockSize: `${rows * rowHeight}px` } : { aspectRatio: `${cols} / ${rows}`, maxInlineSize: `${Math.round(side)}px` };
  const percent = (index: number, count: number) => `${(index / count) * 100}%`;
  const band = (count: number) => `${100 / count}%`;

  return (
    <figure className="heatmap">
      <div className={`heatmap__grid${showRowLabels ? " heatmap__grid--labelled" : ""}`}>
        {showRowLabels ? (
          <ol className="heatmap__row-labels" aria-hidden="true">
            {rowLabels.map((text, index) => (
              <li key={index} className={selected?.row === index ? "heatmap__label heatmap__label--selected" : "heatmap__label"}>
                {text}
              </li>
            ))}
          </ol>
        ) : null}
        <div
          className="heatmap__plot"
          style={plotStyle}
          role="group"
          aria-label={`${label}: ${rows} by ${cols}; use the arrow keys to read the values${onSelect ? " and Enter to choose" : ""}`}
          aria-describedby={readoutId}
          tabIndex={0}
          onKeyDown={onKeyDown}
          onBlur={() => {
            setCursor(null);
            report(null);
          }}
        >
          <canvas
            ref={canvasRef}
            className={onSelect ? "heatmap__canvas heatmap__canvas--choosable" : "heatmap__canvas"}
            width={cols}
            height={rows}
            onPointerMove={(event) => report(cellAt(event))}
            onPointerLeave={() => report(null)}
            onClick={(event) => {
              const cell = cellAt(event);
              if (cell && onSelect) onSelect(cell);
            }}
          />
          {selected?.row !== undefined ? (
            <span className="heatmap__mark heatmap__mark--row" style={{ insetBlockStart: percent(selected.row, rows), blockSize: band(rows) }} aria-hidden="true" />
          ) : null}
          {selected?.col !== undefined ? (
            <span className="heatmap__mark heatmap__mark--col" style={{ insetInlineStart: percent(selected.col, cols), inlineSize: band(cols) }} aria-hidden="true" />
          ) : null}
          {shown ? (
            <span
              className="heatmap__mark heatmap__mark--hover"
              style={{ insetBlockStart: percent(shown.row, rows), blockSize: band(rows), insetInlineStart: percent(shown.col, cols), inlineSize: band(cols) }}
              aria-hidden="true"
            />
          ) : null}
        </div>
        {showColLabels ? (
          <ol className="heatmap__col-labels" style={{ maxInlineSize: plotStyle.maxInlineSize }} aria-hidden="true">
            {colLabels.map((text, index) => (
              <li key={index} className={selected?.col === index ? "heatmap__label heatmap__label--selected" : "heatmap__label"}>
                {text}
              </li>
            ))}
          </ol>
        ) : null}
      </div>
      <p className={compact ? "heatmap__readout visually-hidden" : "heatmap__readout"} id={readoutId} data-testid="heatmap-readout" aria-live="polite">
        {readout}
      </p>
      <figcaption className="heatmap__caption">
        {compact ? null : (
        <span className="heatmap__legend" role="img" aria-label={`Colour scale from ${format(range[0])} to ${format(range[1])}`}>
          <span className="heatmap__legend-end">{format(range[0])}</span>
          <span className="heatmap__ramp" aria-hidden="true">
            {names.map((name) => (
              <span key={name} className="heatmap__swatch" style={{ background: `var(${name})` }} />
            ))}
          </span>
          <span className="heatmap__legend-end">{format(range[1])}</span>
        </span>
        )}
        {top.length > 0 ? (
          <span className="heatmap__strongest">
            Strongest: {top.map((cell) => `${cellName(cell.row, cell.col, rowLabels, colLabels)} ${format(cell.value)}`).join(", ")}.
          </span>
        ) : null}
        {note}
      </figcaption>
    </figure>
  );
}
