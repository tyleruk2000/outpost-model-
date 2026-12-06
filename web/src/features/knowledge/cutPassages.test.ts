import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { cut, firstTwoPassages } from "./cutPassages";

// Expected values come from server/modellab/knowledge/chunks.py `_cut` on the same text.
const sample = Array.from(readFileSync(resolve(process.cwd(), "../server/modellab/datasets/sample.txt"), "utf-8")).slice(0, 4096).join("");

describe("the cutting rule, as the server applies it", () => {
  it.each([
    [600, 80, 544, "paragraph", 464, 963, "paragraph"],
    [44, 0, 43, "whitespace", 43, 83, "whitespace"],
    [48, 8, 46, "whitespace", 38, 83, "whitespace"],
    [32, 16, 30, "whitespace", 14, 46, "whitespace"],
    [2000, 1000, 1755, "paragraph", 755, 2659, "paragraph"],
  ] as const)("matches the server on the built-in sample at %i/%i", (size, overlap, end1, why1, start2, end2, why2) => {
    const pair = firstTwoPassages(sample, size, overlap);
    expect(pair.first).toMatchObject({ start: 0, end: end1, boundary: why1 });
    expect(pair.second).toMatchObject({ start: start2, end: end2, boundary: why2 });
  });

  it("matches the server on line endings, long words, short text, other spaces and characters outside the basic plane", () => {
    const crlf = Array.from("alpha beta gamma delta\r\n\r\nepsilon zeta eta theta iota kappa lambda mu");
    expect(cut(crlf, 0, 32)).toEqual([26, "paragraph"]);
    expect(cut(crlf, 18, 32)).toEqual([49, "whitespace"]);
    expect(cut(Array.from("x".repeat(50)), 0, 32)).toEqual([32, "hard_limit"]);
    expect(cut(Array.from("short"), 0, 32)).toEqual([5, "record_end"]);
    expect(cut(Array.from("aaaa bbbb cccc dddd eeee ffff\u2003gggg hhhh iiii"), 0, 32)).toEqual([30, "whitespace"]);
    expect(cut(Array.from("🪶🪶🪶🪶 feather words go here and more words after"), 0, 32)).toEqual([31, "whitespace"]);
  });

  it("gives one passage when the text ends inside the first", () => {
    expect(firstTwoPassages("A short note.", 44, 0)).toEqual({ first: { start: 0, end: 13, boundary: "record_end", text: "A short note." } });
  });
});
