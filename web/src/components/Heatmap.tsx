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

import { type CSSProperties, type KeyboardEvent, memo, type MouseEvent, type PointerEvent, type ReactNode, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { formatValue } from "./chart";
import "./Heatmap.css";
import { countNumber } from "./partNumbers";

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
  /** On a diverging scale, reserve its neutral colour for exactly zero. */
  onlyZeroNeutral?: boolean;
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
  /** Format only the scale labels, independently of the cell readouts. */
  formatLegendValue?: (value: number) => string;
  /** Shown beside the legend. */
  note?: ReactNode;
  /** Draw the labels beside the map when there are few enough (on by default); the readout uses them either way. */
  drawLabels?: boolean;
  /** Leave out the legend and keep the readout for screen readers only, for maps stacked under one legend. */
  compact?: boolean;
  /** How values map onto the colours (see `HeatCurve`). */
  curve?: HeatCurve;
  /** Cells that cannot have a value, drawn as none. `noneLabel` names them in the readout and legend. */
  isNone?: (row: number, col: number) => boolean;
  noneLabel?: string;
  /** Scale each row to its own largest value instead of the domain. */
  rowScale?: boolean;
  /** Name the strongest cells of this row only (in an attention map, the chosen token's row). */
  strongestRow?: number;
  /** Said after the legend (what the scale is relative to). */
  legendCaption?: string;
  /**
   * Symbols drawn on cells and said in the readout, so a meaning is never carried by colour
   * alone: a value beyond a fixed domain (which the colour clamps), a flipped answer.
   */
  marks?: HeatMark[];
}

/** One cell's symbol and what it means ("▲", "above 1"). */
export interface HeatMark {
  row: number;
  col: number;
  symbol: string;
  label: string;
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

/**
 * How values map onto the colour steps.
 * - "linear": nine equal steps from the low end of the domain (0) to the high end (8).
 * - "sqrt": stretched to show small values, for shares such as attention weights.
 *   The step follows the square root of the value's place in the domain, so the
 *   first steps are narrow: with a domain of 0 to 1 they end at 1.6%, 6.3%, 14%,
 *   25%, 39%, 56%, 77% and 100%. It uses steps 1 to 8 only, so every value, however
 *   small, is visibly coloured; step 0, nearly the colour of the page, is never
 *   mistaken for a weight. A cell that cannot have a value (a masked, later token)
 *   is drawn as none instead (see `isNone`).
 */
export type HeatCurve = "linear" | "sqrt";

const SQRT_STEPS = STEPS - 1;

/** Which colour step `value` falls in: 0 to 8 for "linear", 1 to 8 for "sqrt". */
export function stepOf(value: number, [low, high]: [number, number], curve: HeatCurve = "linear"): number {
  const t = (value - low) / (high - low);
  if (curve === "sqrt") {
    if (!Number.isFinite(t) || t <= 0) return 1;
    return 1 + Math.min(SQRT_STEPS - 1, Math.floor(Math.sqrt(Math.min(1, t)) * SQRT_STEPS));
  }
  if (!Number.isFinite(t)) return 0;
  return Math.max(0, Math.min(STEPS - 1, Math.floor(t * STEPS)));
}

function signedStepOf(value: number, [low, high]: [number, number]): number {
  const middle = (STEPS - 1) / 2;
  if (value === 0) return middle;
  const limit = value < 0 ? -low : high;
  const band = limit > 0 ? Math.min(middle, Math.max(1, Math.ceil(Math.abs(value) * middle / limit))) : middle;
  return middle + Math.sign(value) * band;
}

/** The steps a scale uses, each with the value it runs up to (for a legend). */
export function scaleSteps([low, high]: [number, number], curve: HeatCurve): { step: number; upTo: number }[] {
  if (curve === "sqrt") {
    return Array.from({ length: SQRT_STEPS }, (_, index) => ({ step: index + 1, upTo: low + (high - low) * ((index + 1) / SQRT_STEPS) ** 2 }));
  }
  return Array.from({ length: STEPS }, (_, index) => ({ step: index, upTo: low + ((high - low) * (index + 1)) / STEPS }));
}

/** The colour token of a cell that cannot have a value: a hole in the map, unlike any step. */
const NONE = "--surface-sunken";

export interface HeatLegendProps {
  domain: [number, number];
  scale?: HeatScale;
  curve?: HeatCurve;
  format?: (value: number) => string;
  /** Show the mark for cells that cannot have a value, with this meaning. */
  none?: string;
  /** Said after the scale, for screen readers and on the page (what the numbers are shares of). */
  caption?: string;
}

/** The colour scale: each step with the value it runs up to, or the two ends for a linear scale. */
export function HeatLegend({ domain, scale = "sequential", curve = "linear", format = formatValue, none, caption }: HeatLegendProps) {
  const names = scale === "diverging" ? DIVERGING : SEQUENTIAL;
  if (curve === "linear") {
    return (
      <span className="heatmap__legend" role="img" aria-label={`Colour scale from ${format(domain[0])} to ${format(domain[1])}${caption ? `, ${caption}` : ""}`}>
        <span className="heatmap__legend-end">{format(domain[0])}</span>
        <span className="heatmap__ramp" aria-hidden="true">
          {names.map((name) => (
            <span key={name} className="heatmap__swatch" style={{ background: `var(${name})` }} />
          ))}
        </span>
        <span className="heatmap__legend-end">{format(domain[1])}</span>
        {caption ? <span className="heatmap__legend-caption">{caption}</span> : null}
      </span>
    );
  }
  const steps = scaleSteps(domain, curve);
  const words = steps.map((entry) => `up to ${format(entry.upTo)}`).join(", ");
  return (
    <span
      className="heatmap__legend heatmap__legend--steps"
      role="img"
      aria-label={`Colour scale, stretched to show small values: ${none ? `${none}; ` : ""}${words}${caption ? `; ${caption}` : ""}`}
    >
      {none ? (
        <span className="heatmap__step" aria-hidden="true">
          <span className="heatmap__swatch heatmap__swatch--none" style={{ background: `var(${NONE})` }} />
          <span className="heatmap__step-label">{none}</span>
        </span>
      ) : null}
      {steps.map((entry) => (
        <span key={entry.step} className="heatmap__step" aria-hidden="true">
          <span className="heatmap__swatch" style={{ background: `var(${names[entry.step]})` }} />
          <span className="heatmap__step-label">{format(entry.upTo)}</span>
        </span>
      ))}
      <span className="heatmap__legend-caption" aria-hidden="true">
        stretched to show small values{caption ? `; ${caption}` : ""}
      </span>
    </span>
  );
}

/** Each marked cell once, with its symbols side by side. */
function groupMarks(marks: HeatMark[]): [number, number, string][] {
  const cells = new Map<string, [number, number, string]>();
  for (const mark of marks) {
    const key = `${mark.row}-${mark.col}`;
    const found = cells.get(key);
    if (found) found[2] += mark.symbol;
    else cells.set(key, [mark.row, mark.col, mark.symbol]);
  }
  return [...cells.values()];
}

function cellName(row: number, col: number, rowLabels?: string[], colLabels?: string[]): string {
  const rowName = rowLabels?.[row] ?? `row ${countNumber(row)}`;
  const colName = colLabels?.[col] ?? `column ${countNumber(col)}`;
  return `${rowName} → ${colName}`;
}

export const Heatmap = memo(function Heatmap({
  values,
  rowLabels,
  colLabels,
  scale = "sequential",
  onlyZeroNeutral = false,
  domain,
  onHover,
  onSelect,
  selected,
  label,
  rowHeight,
  maxCell = 28,
  strongest = 3,
  formatValue: format = formatValue,
  formatLegendValue,
  note,
  drawLabels = true,
  compact = false,
  curve = "linear",
  isNone,
  noneLabel = "none",
  rowScale = false,
  strongestRow,
  legendCaption,
  marks,
}: HeatmapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const colLabelsRef = useRef<HTMLOListElement>(null);
  // Every how many columns a label is drawn: 1 while each column is at least one label line wide.
  const [labelEvery, setLabelEvery] = useState(1);
  const [hover, setHover] = useState<HeatCell | null>(null);
  const [cursor, setCursor] = useState<{ row: number; col: number } | null>(null);
  const theme = useThemeVersion();
  const readoutId = useId();
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  // Keyed on the domain's two numbers, not the array, so a caller's fresh array does not repaint every cell.
  const low = domain?.[0];
  const high = domain?.[1];
  const range = useMemo<[number, number]>(
    () => (low !== undefined && high !== undefined ? [low, high] : defaultDomain(values, scale)),
    [low, high, values, scale],
  );
  const names = scale === "diverging" ? DIVERGING : SEQUENTIAL;

  // Paint: every cell in the colour of its step, one fill colour at a time.
  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const styles = getComputedStyle(document.documentElement);
    // The step colours, then the colour for none as one more.
    const colours = [...names, NONE].map((name) => styles.getPropertyValue(name).trim());
    const none = names.length;
    const colourStep = scale === "diverging" && onlyZeroNeutral ? signedStepOf : stepOf;
    const byStep: number[][] = colours.map(() => []);
    values.forEach((row, r) => {
      let rowRange = range;
      if (rowScale) {
        let largest = 0;
        row.forEach((value, c) => {
          if (!isNone?.(r, c) && value > largest) largest = value;
        });
        rowRange = [range[0], largest > range[0] ? largest : range[1]];
      }
      row.forEach((value, c) => {
        (byStep[isNone?.(r, c) ? none : colourStep(value, rowRange, curve)] as number[]).push(r, c);
      });
    });
    context.clearRect(0, 0, cols, rows);
    byStep.forEach((cells, step) => {
      context.fillStyle = colours[step] ?? "";
      for (let i = 0; i < cells.length; i += 2) context.fillRect(cells[i + 1] as number, cells[i] as number, 1, 1);
    });
  }, [values, range, names, rows, cols, theme, curve, isNone, rowScale, scale, onlyZeroNeutral]);

  // Drawn column labels stand on end, one label line wide each. When a column is narrower than
  // that line (many columns, a narrow screen or large text), every nth label is drawn so none
  // runs into the next (lab-5os); the readout and the screens' table twins name every column.
  // Measured again whenever the list's width changes, or a label's length (the text's size).
  const labelsDrawn = drawLabels && colLabels !== undefined && cols <= MAX_LABELS;
  useLayoutEffect(() => {
    const list = colLabelsRef.current;
    if (!list || cols === 0) {
      setLabelEvery(1);
      return;
    }
    const measure = () => {
      const line = Number.parseFloat(getComputedStyle(list).fontSize);
      const band = list.clientWidth / cols;
      setLabelEvery(band > 0 && line > band ? Math.ceil(line / band) : 1);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(list);
    if (list.firstElementChild) observer.observe(list.firstElementChild);
    return () => observer.disconnect();
  }, [cols, labelsDrawn]);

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
    values.forEach((row, r) => {
      if (strongestRow !== undefined && r !== strongestRow) return;
      row.forEach((value, c) => {
        if (!isNone?.(r, c)) cells.push({ row: r, col: c, value });
      });
    });
    const size = (cell: HeatCell) => (scale === "diverging" ? Math.abs(cell.value) : cell.value);
    // Stable: equal values keep reading order.
    return cells.sort((a, b) => size(b) - size(a)).slice(0, strongest);
  }, [values, scale, strongest, strongestRow, isNone]);

  if (rows === 0 || cols === 0) return <p className="heatmap__empty">Nothing to show.</p>;

  const shown = hover ?? (cursor ? { ...cursor, value: values[cursor.row]?.[cursor.col] ?? 0 } : null);
  const shownValue = shown && (isNone?.(shown.row, shown.col) ? noneLabel : format(shown.value));
  const shownMarks = shown ? (marks ?? []).filter((mark) => mark.row === shown.row && mark.col === shown.col) : [];
  const markWords = shownMarks.length > 0 ? ` (${shownMarks.map((mark) => `${mark.symbol} ${mark.label}`).join(", ")})` : "";
  const readout = shown ? `${cellName(shown.row, shown.col, rowLabels, colLabels)}: ${shownValue}${markWords}` : "";
  const showRowLabels = drawLabels && rowLabels !== undefined && rows <= MAX_LABELS;
  const showColLabels = labelsDrawn;
  // The chosen column's label is always drawn, and no other within `labelEvery` of it.
  const colLabelDrawn = (index: number) =>
    index === selected?.col || (index % labelEvery === 0 && (selected?.col === undefined || Math.abs(index - selected.col) >= labelEvery));
  // Square cells, no larger than `maxCell`, and the whole map no taller than `MAX_SIDE`.
  const side = Math.min(cols * maxCell, (MAX_SIDE * cols) / rows);
  const plotStyle: CSSProperties & { "--heatmap-rows"?: number } = rowHeight ? { blockSize: `${rows * rowHeight}px` } : { aspectRatio: `${cols} / ${rows}`, maxInlineSize: `${Math.round(side)}px` };
  // Drawn row labels: the stylesheet keeps each row at least one label line tall (Heatmap.css), so at a large
  // text size the rows grow taller than square instead of the labels running into each other.
  if (showRowLabels) plotStyle["--heatmap-rows"] = rows;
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
          {marks?.length ? (
            <span className="heatmap__symbols" aria-hidden="true">
              {groupMarks(marks).map(([row, col, symbols]) => (
                <span
                  key={`${row}-${col}`}
                  className="heatmap__symbol"
                  data-cell={`${row}-${col}`}
                  style={{ insetBlockStart: percent(row, rows), blockSize: band(rows), insetInlineStart: percent(col, cols), inlineSize: band(cols) }}
                >
                  {symbols}
                </span>
              ))}
            </span>
          ) : null}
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
          <ol ref={colLabelsRef} className="heatmap__col-labels" style={{ maxInlineSize: plotStyle.maxInlineSize }} aria-hidden="true">
            {colLabels.map((text, index) => (
              <li key={index} className={selected?.col === index ? "heatmap__label heatmap__label--selected" : "heatmap__label"}>
                {colLabelDrawn(index) ? text : null}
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
          <HeatLegend
            domain={rowScale ? [range[0], 1] : range}
            scale={scale}
            curve={curve}
            format={formatLegendValue ?? (rowScale ? (value) => `${Math.round(value * 100)}%` : format)}
            none={isNone ? noneLabel : undefined}
            caption={legendCaption}
          />
        )}
        {top.length > 0 ? (
          <span className="heatmap__strongest">
            {strongestRow === undefined ? "Strongest" : `Strongest in ${rowLabels?.[strongestRow] ?? `row ${countNumber(strongestRow)}`}'s row`}: {top.map((cell) => `${cellName(cell.row, cell.col, rowLabels, colLabels)} ${format(cell.value)}`).join(", ")}.
          </span>
        ) : null}
        {note}
      </figcaption>
    </figure>
  );
});
