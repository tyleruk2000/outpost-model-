/**
 * The run step's arithmetic, the same as the Reproduce script's (`examples/hub_models/
 * clipseg_segment.py` `statistics`), so the page's table and the script's printed table
 * give the same numbers. `server/tests/test_hub_lesson_web_statistics.py` recomputes
 * `fixtures/statistics.json` with the script's own function, and `maskMaths.test.ts`
 * checks these functions against it.
 *
 * The model process writes one score between 0 and 1 for each of 352 × 352 squares and
 * each phrase (the sigmoid of CLIPSeg's logits, taken in `segment`), as float32
 * little-endian, phrase by phrase, row by row. The squares are squares of the picture
 * resized to 352 × 352 without keeping its proportions, so one square covers
 * width / 352 by height / 352 of the picture's pixels.
 */

/** CLIPSeg's output grid: 352 × 352 squares for each phrase. */
export const GRID = 352;
const CELLS = GRID * GRID;

/** One phrase's numbers, as `clipseg_segment.PhraseStats`. */
export interface PhraseStats {
  /** The highest score, and the first square in row order that has it (row and column 0 to 351). */
  highest: number;
  highestRow: number;
  highestCol: number;
  /** That square's centre in the picture's pixels. */
  highestX: number;
  highestY: number;
  /** The mean of all 123,904 scores. */
  mean: number;
  /** The squares whose score is at or above the threshold, and their share of all of them. */
  cellsAtOrAbove: number;
  share: number;
  /** [x0, y0, x1, y1]: the centres of the outermost squares at or above, in the picture's pixels; null when none is. */
  box: [number, number, number, number] | null;
}

/** A square's centre along one side, in the picture's pixels: `floor((cell + 0.5) * pixels / 352)`, as the script's `_x`. */
export function pixelOf(cell: number, pixels: number): number {
  return Math.floor((cell + 0.5) * pixels / GRID);
}

const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** The `maps` field of `GET /api/hub-lesson/runs/latest`: base64 of float32 little-endian scores. */
export function decodeScores(base64: string): Float32Array {
  const text = atob(base64);
  if (text.length % 4 !== 0) throw new Error("The scores are not whole float32 values.");
  const bytes = new Uint8Array(text.length);
  for (let index = 0; index < text.length; index++) bytes[index] = text.charCodeAt(index);
  return scoresFromBytes(bytes.buffer);
}

/** Float32 little-endian scores from their bytes, as the model process wrote them (`maps.f32`). */
export function scoresFromBytes(buffer: ArrayBuffer): Float32Array {
  if (buffer.byteLength % 4 !== 0) throw new Error("The scores are not whole float32 values.");
  if (littleEndian) return new Float32Array(buffer);
  const view = new DataView(buffer);
  const scores = new Float32Array(buffer.byteLength / 4);
  for (let index = 0; index < scores.length; index++) scores[index] = view.getFloat32(index * 4, true);
  return scores;
}

function checkLength(scores: Float32Array, phrases: number): void {
  if (scores.length !== phrases * CELLS) {
    throw new Error(`Expected ${phrases} × 123,904 scores, one for each square of each phrase; got ${scores.length.toLocaleString("en-GB")}.`);
  }
}

/**
 * Each phrase's numbers at `threshold`, for a picture of `width` × `height` pixels (its
 * size after its EXIF rotation, as the model process reports it). A score counts when it
 * is at or above the threshold; the float32 scores are compared as doubles, as the script
 * compares them.
 */
export function statisticsAt(scores: Float32Array, phrases: number, threshold: number, width: number, height: number): PhraseStats[] {
  checkLength(scores, phrases);
  const rows: PhraseStats[] = [];
  for (let phrase = 0; phrase < phrases; phrase++) {
    const start = phrase * CELLS;
    let highest = -Infinity;
    let highestAt = 0;
    let sum = 0;
    let count = 0;
    let rowMin = GRID, rowMax = -1, colMin = GRID, colMax = -1;
    for (let row = 0; row < GRID; row++) {
      const rowStart = start + row * GRID;
      for (let col = 0; col < GRID; col++) {
        const score = scores[rowStart + col]!;
        sum += score;
        if (score > highest) {
          highest = score;
          highestAt = row * GRID + col;
        }
        if (score >= threshold) {
          count++;
          if (row < rowMin) rowMin = row;
          if (row > rowMax) rowMax = row;
          if (col < colMin) colMin = col;
          if (col > colMax) colMax = col;
        }
      }
    }
    const highestRow = Math.floor(highestAt / GRID);
    const highestCol = highestAt % GRID;
    rows.push({
      highest, highestRow, highestCol,
      highestX: pixelOf(highestCol, width), highestY: pixelOf(highestRow, height),
      mean: sum / CELLS,
      cellsAtOrAbove: count,
      share: count / CELLS,
      box: count === 0 ? null : [pixelOf(colMin, width), pixelOf(rowMin, height), pixelOf(colMax, width), pixelOf(rowMax, height)],
    });
  }
  return rows;
}

/** One phrase's score at a square. */
export function scoreAt(scores: Float32Array, phrase: number, row: number, col: number): number {
  return scores[phrase * CELLS + row * GRID + col]!;
}

/**
 * One phrase's mask as RGBA alpha on a 352 × 352 grid: `fill` for a square at or above
 * the threshold, `edge` for such a square beside one that is not (or beside the grid's
 * edge), 0 elsewhere. The page colours it with the phrase's series colour and stretches
 * it over the picture, so the outline as well as the fill marks the mask.
 */
export function maskAlpha(scores: Float32Array, phrase: number, threshold: number, fill: number, edge: number): Uint8ClampedArray<ArrayBuffer> {
  const start = phrase * CELLS;
  const pixels = new Uint8ClampedArray(new ArrayBuffer(CELLS * 4));
  const inside = (row: number, col: number) =>
    row >= 0 && row < GRID && col >= 0 && col < GRID && scores[start + row * GRID + col]! >= threshold;
  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      if (!inside(row, col)) continue;
      const border = !inside(row - 1, col) || !inside(row + 1, col) || !inside(row, col - 1) || !inside(row, col + 1);
      const at = (row * GRID + col) * 4;
      pixels[at] = 255;
      pixels[at + 1] = 255;
      pixels[at + 2] = 255;
      pixels[at + 3] = border ? edge : fill;
    }
  }
  return pixels;
}

/**
 * A ring of casing around one phrase's mask, as RGBA alpha: 255 for a square outside the
 * mask whose nearest mask square is `distance` squares away (side or corner), 0 elsewhere.
 * The page draws ring 1 in a dark ink and ring 2 in a light one under the mask's coloured
 * outline, so every outline has a dark edge against a light picture and a light edge
 * against a dark one, whatever the series colour and the theme.
 */
export function maskCasing(scores: Float32Array, phrase: number, threshold: number, distance: 1 | 2 = 1): Uint8ClampedArray<ArrayBuffer> {
  const start = phrase * CELLS;
  const pixels = new Uint8ClampedArray(new ArrayBuffer(CELLS * 4));
  const inside = (row: number, col: number) =>
    row >= 0 && row < GRID && col >= 0 && col < GRID && scores[start + row * GRID + col]! >= threshold;
  const within = (row: number, col: number, reach: number) => {
    for (let dr = -reach; dr <= reach; dr++) for (let dc = -reach; dc <= reach; dc++) if (inside(row + dr, col + dc)) return true;
    return false;
  };
  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      if (inside(row, col) || !within(row, col, distance) || (distance === 2 && within(row, col, 1))) continue;
      const at = (row * GRID + col) * 4;
      pixels[at] = 255;
      pixels[at + 1] = 255;
      pixels[at + 2] = 255;
      pixels[at + 3] = 255;
    }
  }
  return pixels;
}

export interface RunRequestHeader {
  phrases: string[];
  picture: "own" | "example";
  operation_id: string;
}

/**
 * The `X-Hub-Lesson-Request` header's value: JSON in ASCII, with every other character
 * written as `\uXXXX`, because a browser refuses a header value outside Latin-1 and the
 * phrases must not go in the address (`server/modellab/hub_lesson/runs.py` `parse_request`).
 */
export function requestHeader(request: RunRequestHeader): string {
  return JSON.stringify(request).replace(/[\u007f-￿]/g, (character) => `\\u${character.charCodeAt(0).toString(16).padStart(4, "0")}`);
}
