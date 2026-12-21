import { describe, expect, it } from "vitest";
import headers from "./fixtures/requestHeaders.json";
import expected from "./fixtures/statistics.json";
import { GRID, decodeScores, requestHeader, statisticsAt } from "./maskMaths";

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
