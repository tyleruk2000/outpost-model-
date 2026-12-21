/**
 * The result drawn: the run's picture, and over it one layer per phrase, the squares
 * whose score is at or above the threshold, filled lightly and outlined at full strength
 * in that phrase's series colour (`--series-1` to `--series-4`), so the mask's edge
 * shows without relying on its colour. A one-square casing in a dark ink
 * (`--hub-mask-casing`) runs just outside the outline and a second in a light ink
 * (`--hub-mask-casing-light`) outside that, so the outline shows on a light picture and on
 * a dark one, whatever its colour: green and amber alone are under 3:1 against white.
 *
 * Sizes. The model process reports the picture's width and height after its EXIF
 * rotation (`reply.image_width`, `image_height`); the box is drawn at that shape, not at
 * the file header's. The 352 × 352 squares are squares of the picture resized without
 * keeping its proportions, so each layer is a 352 × 352 canvas stretched over the whole
 * box, one canvas pixel a square, drawn without smoothing.
 *
 * Keyboard. The picture is focusable; the arrow keys move a cursor one square (with
 * Shift, 16). A visible line follows every key; a polite live line reads every phrase's
 * score at the square once the cursor has rested there for a moment, so holding an arrow
 * key does not queue one announcement per square for a screen reader. The
 * legend under the picture is its text alternative: each phrase, its colour's name, and
 * how many squares and where.
 */
import { type CSSProperties, type KeyboardEvent, useEffect, useId, useMemo, useRef, useState } from "react";
import { ControlHelp, useExplained } from "../../components/ControlHelp";
import { useThemeVersion } from "../../components/Heatmap";
import { GRID, maskAlpha, maskCasing, type PhraseStats, scoreAt } from "./maskMaths";
import { PictureCanvas } from "./PictureChooser";

/** Fill and outline strength of a mask, out of 255. */
const FILL = 96;
const EDGE = 255;
const BIG_STEP = 16;
/** How long the cursor rests before its square is spoken, in milliseconds. */
const SETTLE_MS = 300;
const count = (value: number) => value.toLocaleString("en-GB");
export const SERIES_NAMES = ["blue", "orange", "green", "amber"] as const;

/** One phrase's mask on a 352 × 352 canvas, coloured with its series token. */
function MaskLayer({ scores, phrase, threshold, hidden }: { scores: Float32Array; phrase: number; threshold: number; hidden: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const theme = useThemeVersion();
  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext("2d");
    if (!element || !context) return;
    const started = performance.now();
    const style = getComputedStyle(element);
    // Three alpha shapes, each coloured with `source-in` on a canvas of its own and drawn
    // in turn: the light ring two squares out, the dark ring one square out, then the mask.
    const shape = (alpha: Uint8ClampedArray<ArrayBuffer>, colour: string) => {
      const made = document.createElement("canvas");
      made.width = GRID;
      made.height = GRID;
      const target = made.getContext("2d");
      if (!target) return null;
      target.globalCompositeOperation = "source-over";
      target.putImageData(new ImageData(alpha, GRID, GRID), 0, 0);
      target.globalCompositeOperation = "source-in";
      target.fillStyle = colour;
      target.fillRect(0, 0, GRID, GRID);
      target.globalCompositeOperation = "source-over";
      return made;
    };
    context.clearRect(0, 0, GRID, GRID);
    for (const made of [
      shape(maskCasing(scores, phrase, threshold, 2), style.getPropertyValue("--hub-mask-casing-light").trim()),
      shape(maskCasing(scores, phrase, threshold, 1), style.getPropertyValue("--hub-mask-casing").trim()),
      shape(maskAlpha(scores, phrase, threshold, FILL, EDGE), style.getPropertyValue(`--series-${phrase + 1}`).trim()),
    ]) if (made) context.drawImage(made, 0, 0);
    performance.measure("hub-lesson.mask-layer", { start: started });
  }, [scores, phrase, threshold, theme]);
  return <canvas ref={canvas} className="hub-mask__layer" width={GRID} height={GRID} hidden={hidden} aria-hidden="true"
    data-series={phrase + 1} />;
}

/** The legend's line for one phrase, after its name and colour: the text alternative of its layer. */
export function maskSentence(stats: PhraseStats, threshold: number): string {
  const at = threshold.toFixed(2);
  if (stats.cellsAtOrAbove === 0) return `no square at or above ${at}; the highest score is ${stats.highest.toFixed(4)}.`;
  const [x0, y0, x1, y1] = stats.box!;
  return `${count(stats.cellsAtOrAbove)} of 123,904 squares (${(stats.share * 100).toFixed(2)}%) at or above ${at}, `
    + `from (${x0}, ${y0}) to (${x1}, ${y1}) in the picture’s pixels; the highest score, ${stats.highest.toFixed(4)}, is at row ${stats.highestRow}, column ${stats.highestCol}.`;
}

export function MaskOverlay({ bitmap, width, height, scores, phrases, stats, threshold, shown, onShown, describedBy, pictureAbsent, subject }: {
  /** The run's picture, decoded with its EXIF orientation; null while it loads. */
  bitmap: ImageBitmap | null;
  /** The picture's size as the model process read it. */
  width: number;
  height: number;
  scores: Float32Array;
  phrases: string[];
  stats: PhraseStats[];
  threshold: number;
  shown: boolean[];
  onShown: (phrase: number, show: boolean) => void;
  /** The ids of the text that explains the picture. */
  describedBy?: string;
  /** True when no picture will come (a recorded run's): only the masks are drawn. */
  pictureAbsent?: boolean;
  /** What the box shows, for a screen reader; "Your picture with each phrase’s mask" when not given. */
  subject?: string;
}) {
  const legendId = useId();
  const showLabel = useId();
  const { help } = useExplained("hubLesson.run.show_phrase");
  const [cursor, setCursor] = useState<{ row: number; col: number } | null>(null);
  const readout = useMemo(() => {
    if (!cursor) return "";
    const parts = phrases.map((phrase, index) => `${phrase} ${scoreAt(scores, index, cursor.row, cursor.col).toFixed(4)}`);
    return `row ${cursor.row}, column ${cursor.col}: ${parts.join(", ")}`;
  }, [cursor, phrases, scores]);
  const [spoken, setSpoken] = useState("");
  useEffect(() => {
    if (!readout) {
      setSpoken("");
      return;
    }
    const timer = setTimeout(() => setSpoken(readout), SETTLE_MS);
    return () => clearTimeout(timer);
  }, [readout]);
  const move = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.shiftKey ? BIG_STEP : 1;
    const moves: Record<string, [number, number]> = { ArrowUp: [-step, 0], ArrowDown: [step, 0], ArrowLeft: [0, -step], ArrowRight: [0, step] };
    const by = moves[event.key];
    if (!by) return;
    event.preventDefault();
    setCursor((at) => {
      const from = at ?? { row: stats[0]?.highestRow ?? 0, col: stats[0]?.highestCol ?? 0 };
      return { row: Math.min(GRID - 1, Math.max(0, from.row + by[0])), col: Math.min(GRID - 1, Math.max(0, from.col + by[1])) };
    });
  };
  const mismatch = bitmap !== null && (bitmap.width !== width || bitmap.height !== height);
  const cell = 100 / GRID;
  return <div className="hub-result-picture">
    <div className="hub-mask" tabIndex={0} role="group"
      aria-label={`${subject ?? "Your picture with each phrase’s mask"} at the threshold ${threshold.toFixed(2)}. The arrow keys move a cursor one square, Shift and an arrow 16.`}
      aria-describedby={[legendId, describedBy].filter(Boolean).join(" ")}
      style={{ "--hub-mask-width": String(width), "--hub-mask-height": String(height) } as CSSProperties}
      onKeyDown={move}
      onFocus={() => setCursor((at) => at ?? { row: stats[0]?.highestRow ?? 0, col: stats[0]?.highestCol ?? 0 })}
      onBlur={() => setCursor(null)}>
      {bitmap
        ? <span aria-hidden="true"><PictureCanvas bitmap={bitmap} className="hub-mask__picture" label="" /></span>
        : pictureAbsent ? null : <span className="hub-mask__loading">Reading the picture…</span>}
      {phrases.map((_, index) => <MaskLayer key={index} scores={scores} phrase={index} threshold={threshold} hidden={!shown[index]} />)}
      {cursor && <span className="hub-mask__cursor" aria-hidden="true"
        style={{ insetInlineStart: `${cursor.col * cell}%`, insetBlockStart: `${cursor.row * cell}%`, inlineSize: `${cell}%`, blockSize: `${cell}%` }} />}
    </div>
    <p className="visually-hidden" aria-live="polite" data-testid="mask-readout">{spoken}</p>
    {cursor && <p className="hub-quiet hub-mask__readout" aria-hidden="true">{readout}</p>}
    {mismatch && <p className="hub-refusal" role="note">
      The browser drew this picture at {bitmap.width} × {bitmap.height} pixels, but the model process read it at {width} × {height}, so the squares may not line up with it.
    </p>}
    <span hidden id={showLabel}>Show</span>
    <ControlHelp {...help} />
    <ul className="hub-legend" id={legendId} aria-label="The phrases, their colours and their masks">
      {phrases.map((phrase, index) => {
        const nameId = `${legendId}-${index}`;
        return <li key={index} className="hub-legend__item">
          <span className="hub-legend__swatch" data-series={index + 1} aria-hidden="true" />
          <label className="hub-legend__show">
            <input data-explain="hubLesson.run.show_phrase" aria-describedby={help.describedId} type="checkbox" checked={shown[index] ?? true} aria-labelledby={`${showLabel} ${nameId}`}
              onChange={(event) => onShown(index, event.target.checked)} />
            <span aria-hidden="true">Show</span>
          </label>
          <span className="hub-legend__text">
            <span className="hub-legend__name" id={nameId}>{phrase}</span>, {SERIES_NAMES[index]}{shown[index] === false ? " (Hidden)" : ""}
            {stats[index] ? `: ${maskSentence(stats[index], threshold)}` : "."}
          </span>
        </li>;
      })}
    </ul>
  </div>;
}
