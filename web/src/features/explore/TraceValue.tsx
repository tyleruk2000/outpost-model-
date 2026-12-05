/**
 * One input or output of a walkthrough step, drawn as what it is:
 * - a vector as a strip of cells (rows of up to 64), coloured by sign and size, with
 *   the exact number under the pointer, or under the cursor that the arrow keys move
 *   once the strip has focus (Home and End go to the ends, Up and Down a row), and a
 *   button to copy the whole vector as a list. Drawn on a canvas at one pixel per
 *   number, so a 1,152-number MLP vector costs no more than a short one.
 * - a matrix as a `Heatmap`, with the row in use marked;
 * - a scalar as a number.
 *
 * Numbers are shown exactly as the server sent them (rounded to 4 places there). A
 * score the causal mask set to minus infinity arrives as null and is drawn as none.
 */

import { Explained } from "../../components/ControlHelp";
import { type KeyboardEvent, type PointerEvent, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { StepValue } from "../../api/types";
import { HeatLegend, Heatmap, stepOf, useThemeVersion } from "../../components/Heatmap";
import { exactText, visibleText } from "../../components/TokenStrip";
import { formatShape } from "./walk";

/** The most cells a strip puts on one row. */
const ROW = 64;
/** Each row of cells is this tall, in pixels, and a cell at most this wide. */
const CELL_HEIGHT = 14;
const MAX_CELL_WIDTH = 40;
/** Each cell's token is written under a one-row vector of at most this many. */
const LABELLED = 32;
const DIVERGING = ["--diverge-neg-4", "--diverge-neg-3", "--diverge-neg-2", "--diverge-neg-1", "--diverge-mid", "--diverge-pos-1", "--diverge-pos-2", "--diverge-pos-3", "--diverge-pos-4"];
const SEQUENTIAL = Array.from({ length: 9 }, (_, step) => `--heat-${step}`);
const NONE = "--surface-sunken";

/** Values that are shares of 1 (attention weights, probabilities) are drawn on a 0-to-1 scale stretched to show small ones. */
function isShare(value: StepValue): boolean {
  return value.name === "attention" || value.name === "probabilities";
}

/** The exact number as sent, or what null stands for. */
export function exactNumber(value: number | null | undefined): string {
  if (value === null || value === undefined) return "−∞ (masked)";
  return String(value);
}

function entryName(value: StepValue, index: number): string {
  const label = value.labels?.[index];
  return `${value.name}[${index}]${label !== undefined ? ` (${exactText(label)})` : ""}`;
}

function describe(values: (number | null)[], value: StepValue): string {
  const numbers = values.filter((one): one is number => one !== null);
  if (numbers.length === 0) return "";
  let low = 0;
  let high = 0;
  values.forEach((one, index) => {
    if (one === null) return;
    if (one < (values[low] ?? Infinity) || values[low] === null) low = index;
    if (one > (values[high] ?? -Infinity) || values[high] === null) high = index;
  });
  const length = Math.sqrt(numbers.reduce((sum, one) => sum + one * one, 0));
  const masked = values.length - numbers.length;
  return [
    `smallest ${exactNumber(values[low])} at ${entryName(value, low)}`,
    `largest ${exactNumber(values[high])} at ${entryName(value, high)}`,
    isShare(value) ? `sum ${numbers.reduce((sum, one) => sum + one, 0).toFixed(4)}` : `length ${length.toFixed(2)}`,
    masked ? `${masked} masked` : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

function VectorStrip({ value }: { value: StepValue }) {
  const values = value.values as (number | null)[];
  const n = values.length;
  const cols = Math.min(ROW, n);
  const rows = Math.ceil(n / cols);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
  const [copied, setCopied] = useState<"yes" | "failed" | null>(null);
  const theme = useThemeVersion();
  const readoutId = useId();
  const share = isShare(value);
  const domain = useMemo<[number, number]>(() => {
    if (share) return [0, 1];
    let size = 0;
    for (const one of values) if (one !== null) size = Math.max(size, Math.abs(one));
    return [-(size || 1), size || 1];
  }, [values, share]);

  useLayoutEffect(() => {
    const context = canvasRef.current?.getContext("2d");
    if (!context) return;
    const styles = getComputedStyle(document.documentElement);
    const names = share ? SEQUENTIAL : DIVERGING;
    const colours = names.map((name) => styles.getPropertyValue(name).trim());
    const none = styles.getPropertyValue(NONE).trim();
    context.clearRect(0, 0, cols, rows);
    values.forEach((one, index) => {
      context.fillStyle = one === null ? none : (colours[stepOf(one, domain, share ? "sqrt" : "linear")] ?? none);
      context.fillRect(index % cols, Math.floor(index / cols), 1, 1);
    });
  }, [values, cols, rows, domain, share, theme]);

  const at = (event: PointerEvent<HTMLCanvasElement>): number | null => {
    const box = event.currentTarget.getBoundingClientRect();
    if (box.width <= 0 || box.height <= 0) return null;
    const col = Math.floor(((event.clientX - box.left) / box.width) * cols);
    const row = Math.floor(((event.clientY - box.top) / box.height) * rows);
    const index = row * cols + col;
    return col >= 0 && col < cols && row >= 0 && index < n ? index : null;
  };

  const onKeyDown = (event: KeyboardEvent) => {
    const from = cursor ?? -1;
    const moves: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: cols, ArrowUp: -cols };
    let next: number | null = null;
    if (event.key in moves) next = Math.max(from, 0) + (moves[event.key] as number);
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = n - 1;
    if (next === null) return;
    event.preventDefault();
    setCursor(Math.max(0, Math.min(n - 1, next)));
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(`[${values.map((one) => (one === null ? "-inf" : String(one))).join(", ")}]`);
      setCopied("yes");
    } catch {
      setCopied("failed");
    }
  };

  const shown = hover ?? cursor;
  const cut = value.shape[0] !== undefined && value.shape[0] > n;
  const marker = shown === null ? null : { left: `${((shown % cols) / cols) * 100}%`, top: `${(Math.floor(shown / cols) / rows) * 100}%`, width: `${100 / cols}%`, height: `${100 / rows}%` };

  return (
    <div className="trace-vector">
      <div
        className="trace-vector__plot"
        role="group"
        tabIndex={0}
        aria-label={`${value.name}, ${n} numbers${cut ? `: the ${n} highest of ${value.shape[0]}` : ""}; use the arrow keys to read each`}
        aria-describedby={readoutId}
        data-own-arrows=""
        onKeyDown={onKeyDown}
        // Focus puts the cursor on the first number, so it is read out at once.
        onFocus={() => setCursor((at) => at ?? 0)}
        onBlur={() => setCursor(null)}
        // Rows of a steady height, however wide the box; a short vector's cells no wider than a token's.
        style={{ blockSize: `${rows * CELL_HEIGHT}px`, maxInlineSize: `${cols * MAX_CELL_WIDTH}px` }}
      >
        <canvas
          ref={canvasRef}
          className="trace-vector__canvas"
          width={cols}
          height={rows}
          onPointerMove={(event) => setHover(at(event))}
          onPointerLeave={() => setHover(null)}
        />
        {marker ? <span className="trace-vector__mark" style={{ insetInlineStart: marker.left, insetBlockStart: marker.top, inlineSize: marker.width, blockSize: marker.height }} aria-hidden="true" /> : null}
      </div>
      {value.labels && rows === 1 && n <= LABELLED ? (
        <ol className="trace-vector__labels" aria-hidden="true" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))`, maxInlineSize: `${cols * MAX_CELL_WIDTH}px` }}>
          {value.labels.map((label, index) => (
            <li key={index} title={exactText(label)}>
              {visibleText(label) || "∅"}
            </li>
          ))}
        </ol>
      ) : null}
      <p className="trace-vector__readout" id={readoutId} data-testid="vector-readout" aria-live="polite">
        {shown !== null ? `${entryName(value, shown)} = ${exactNumber(values[shown])}` : describe(values, value)}
      </p>
      <div className="trace-vector__foot">
        <HeatLegend
          domain={domain}
          scale={share ? "sequential" : "diverging"}
          curve={share ? "sqrt" : "linear"}
          format={(one) => (share ? `${Math.round(one * 100)}%` : one.toFixed(2))}
          none={values.some((one) => one === null) ? "masked" : undefined}
        />
        <Explained action="explore.trace.copy">
          {control => <button {...control} type="button" className="button button--small" onClick={() => void copy()} aria-label={`Copy ${value.name} as a list`}>
            Copy as a list
          </button>}
        </Explained>
        <span className="trace-vector__copied" role="status">
          {copied === "yes" ? "Copied." : copied === "failed" ? "The browser would not copy; select the numbers from the readout instead." : ""}
        </span>
      </div>
    </div>
  );
}

function MatrixView({ value }: { value: StepValue }) {
  const raw = value.values as (number | null)[][];
  const values = useMemo(() => raw.map((row) => row.map((one) => one ?? 0)), [raw]);
  const isNone = useMemo(() => (raw.some((row) => row.includes(null)) ? (r: number, c: number) => raw[r]?.[c] === null : undefined), [raw]);
  const selected = useMemo(() => (value.row !== null ? { row: value.row } : undefined), [value.row]);
  const rowLabels = useMemo(() => value.labels?.map((label) => (["query", "key", "value"].includes(label) && value.name === "query, key, value" ? label : exactText(label))), [value.labels, value.name]);
  const shownRows = raw.length;
  const shownCols = raw[0]?.length ?? 0;
  const [allRows, allCols] = value.shape;
  const cut = (allRows !== undefined && allRows > shownRows) || (allCols !== undefined && allCols > shownCols);
  return (
    <>
      <Heatmap values={values} rowLabels={rowLabels} scale="diverging" selected={selected} label={value.name} maxCell={16} isNone={isNone} noneLabel="masked" strongest={0} formatValue={(one) => String(one)} />
      {cut ? (
        <p className="trace-value__note">
          Showing {shownRows} of its {allRows} rows{value.row !== null ? ", around the row in use (marked)" : ""}, and {shownCols} of its {allCols} columns.
        </p>
      ) : value.row !== null ? (
        <p className="trace-value__note">The row in use is marked.</p>
      ) : null}
    </>
  );
}

export function TraceValue({ value }: { value: StepValue }) {
  let body;
  if (value.kind === "scalar") body = <p className="trace-value__scalar num">{exactNumber((value.values as (number | null)[])[0])}</p>;
  else if (value.kind === "matrix") body = <MatrixView value={value} />;
  else body = <VectorStrip value={value} />;
  return (
    <figure className="trace-value">
      <figcaption className="trace-value__name">
        <span>{value.name}</span> <code className="trace-value__shape">{formatShape(value.shape)}</code>
      </figcaption>
      {body}
    </figure>
  );
}
