import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import measurement from "../../../../runtime/hub_models/measurement.json";
import recorded from "./fixtures/recorded-example-run.json";
import headers from "./fixtures/requestHeaders.json";
import expected from "./fixtures/statistics.json";
import { GRID, decodeScores, maskCasing, requestHeader, scoresFromBytes, statisticsAt } from "./maskMaths";

/** The three score grids `server/tests/test_hub_lesson_web_statistics.py` `known_scores` describes, as float32. */
function knownScores(): Float32Array {
  const scores = new Float32Array(3 * GRID * GRID);
  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      const at = row * GRID + col;
      scores[at] = Math.fround(((row * 31 + col * 17) % 1000) / 1000);
      scores[GRID * GRID + at] = row >= 100 && row < 140 && col >= 200 && col < 260 ? 0.5 : 0.25;
      scores[2 * GRID * GRID + at] = row === 7 && col >= 10 && col <= 12 ? 0.3125 : 0.0625;
    }
  }
  return scores;
}

describe("statisticsAt", () => {
  const scores = knownScores();
  for (const want of expected.cases) {
    it(`equals the Reproduce script's statistics at ${want.threshold} for a ${want.image_width} × ${want.image_height} picture`, () => {
      const got = statisticsAt(scores, 3, want.threshold, want.image_width, want.image_height);
      expect(got).toHaveLength(3);
      got.forEach((row, index) => {
        const python = want.phrases[index]!;
        expect(row.highest).toBe(python.highest);
        expect([row.highestRow, row.highestCol, row.highestX, row.highestY])
          .toEqual([python.highest_row, python.highest_col, python.highest_x, python.highest_y]);
        expect(row.cellsAtOrAbove).toBe(python.cells_at_or_above);
        expect(row.share).toBe(python.share);
        expect(row.box).toEqual(python.box);
        expect(Math.abs(row.mean - python.mean)).toBeLessThan(1e-6);
      });
    });
  }

  it("counts a score exactly at the threshold as in the mask", () => {
    const plane = new Float32Array(GRID * GRID).fill(0.5);
    expect(statisticsAt(plane, 1, 0.5, 352, 352)[0]!.cellsAtOrAbove).toBe(GRID * GRID);
    expect(statisticsAt(plane, 1, 0.55, 352, 352)[0]!.cellsAtOrAbove).toBe(0);
  });

  it("refuses scores of the wrong length rather than reading past them", () => {
    expect(() => statisticsAt(new Float32Array(10), 1, 0.5, 10, 10)).toThrow(/123,904/);
  });
});

describe("decodeScores", () => {
  it("reads base64 float32 little-endian, phrase by phrase", () => {
    const bytes = new Uint8Array(new Float32Array([0.25, 1, 0, 0.5]).buffer);
    const base64 = btoa(String.fromCharCode(...bytes));
    expect([...decodeScores(base64)]).toEqual([0.25, 1, 0, 0.5]);
  });

  it("refuses a length that is not whole float32 values", () => {
    expect(() => decodeScores(btoa("abc"))).toThrow();
  });
});

describe("requestHeader", () => {
  it("is ASCII JSON, with every other character written as \\uXXXX", () => {
    const header = requestHeader({ phrases: ["a café", "un chat 🐈"], picture: "own", operation_id: "6f1c2d3e-4b5a-4c6d-8e9f-0a1b2c3d4e5f" });
    expect(/^[\x20-\x7e]*$/.test(header)).toBe(true);
    expect(header).toContain("a caf\\u00e9");
    expect(JSON.parse(header)).toEqual({ phrases: ["a café", "un chat 🐈"], picture: "own", operation_id: "6f1c2d3e-4b5a-4c6d-8e9f-0a1b2c3d4e5f" });
  });
});

describe("requestHeader and the server", () => {
  for (const want of headers.cases) {
    it(`still writes the header the server test reads back for ${JSON.stringify(want.phrases)}`, () => {
      const { header, ...request } = want;
      expect(requestHeader(request as Parameters<typeof requestHeader>[0])).toBe(header);
    });
  }
});

describe("the recorded run of the example picture", () => {
  const bytes = readFileSync("src/features/hubLesson/fixtures/recorded-example-maps.f32");
  const scores = scoresFromBytes(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  const { image_width: width, image_height: height } = recorded.result.reply;

  it("gives the measurement record's statistics at 0.5 (run f14, measured on the owner's Mac)", () => {
    expect(measurement.example_statistics.run).toBe("f14-locked-code");
    const got = statisticsAt(scores, 3, 0.5, width, height);
    got.forEach((row, index) => {
      const want = measurement.example_statistics.phrases[index]!;
      expect(Number(row.highest.toFixed(4))).toBe(want.highest);
      expect(Number(row.mean.toFixed(4))).toBe(want.mean);
      expect([row.highestRow, row.highestCol]).toEqual(want.highest_square);
      expect([row.highestX, row.highestY]).toEqual(want.highest_pixel);
      expect(row.cellsAtOrAbove).toBe(want.squares_at_or_above);
      expect(row.box).toEqual(want.box);
    });
  });

  it("recomputes at 0.3: every mask grows", () => {
    const at5 = statisticsAt(scores, 3, 0.5, width, height);
    const at3 = statisticsAt(scores, 3, 0.3, width, height);
    at3.forEach((row, index) => expect(row.cellsAtOrAbove).toBeGreaterThan(at5[index]!.cellsAtOrAbove));
  });
});

describe("maskCasing", () => {
  it("marks the squares just outside a mask, so its outline has a dark edge on any picture", () => {
    const scores = new Float32Array(GRID * GRID).fill(0.1);
    for (let row = 10; row < 13; row++) for (let col = 20; col < 23; col++) scores[row * GRID + col] = 0.9;
    const casing = maskCasing(scores, 0, 0.5);
    const alpha = (row: number, col: number) => casing[(row * GRID + col) * 4 + 3];
    expect(alpha(11, 21)).toBe(0); // inside
    expect(alpha(10, 20)).toBe(0); // the mask's own edge
    expect(alpha(9, 19)).toBe(255); // a corner outside
    expect(alpha(11, 23)).toBe(255); // beside it
    expect(alpha(14, 21)).toBe(0); // two away
    let marked = 0;
    for (let index = 3; index < casing.length; index += 4) if (casing[index] === 255) marked++;
    expect(marked).toBe(5 * 5 - 3 * 3);
  });

  it("marks a second ring, two squares out, for the light edge a dark picture needs", () => {
    const scores = new Float32Array(GRID * GRID).fill(0.1);
    for (let row = 10; row < 13; row++) for (let col = 20; col < 23; col++) scores[row * GRID + col] = 0.9;
    const outer = maskCasing(scores, 0, 0.5, 2);
    const alpha = (row: number, col: number) => outer[(row * GRID + col) * 4 + 3];
    expect(alpha(9, 19)).toBe(0); // the first ring
    expect(alpha(8, 18)).toBe(255); // a corner of the second
    expect(alpha(11, 24)).toBe(255); // beside it
    expect(alpha(11, 25)).toBe(0); // three away
    let marked = 0;
    for (let index = 3; index < outer.length; index += 4) if (outer[index] === 255) marked++;
    expect(marked).toBe(7 * 7 - 5 * 5);
  });
});
