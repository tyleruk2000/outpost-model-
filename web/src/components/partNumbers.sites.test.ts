import { describe, expect, it } from "vitest";

/**
 * A screen that writes a layer, block, head, neuron or token position next to a "+ 1"
 * numbers it from 1, bypassing `partNumbers.ts` (DESIGN.md, "Numbering the parts of a
 * model"). A list counted in order uses `countNumber` instead, so its intent is named.
 */
const PART_PLUS_ONE = /\b(?:layers?|heads?|blocks?|neurons?|positions?|tokens?|rows?|windows?)\b(?:\s|<[^<>{}]*>)*\$?\{[^{}]*\+\s*1\b[^{}]*\}/gi;
/** Numbers made with `+ 1` in a list of part labels: `(_, i) => i + 1`, `String(i + 1)`. */
const LIST_PLUS_ONE = /\(\s*_\s*,\s*\w+\s*\)\s*=>\s*\w+\s*\+\s*1\b|String\(\s*\w+\s*\+\s*1\s*\)/g;

describe("every screen numbers model parts through partNumbers.ts", () => {
  it("finds no layer, block, head, neuron or token position written with + 1 in web/src", async () => {
    const { readdirSync, readFileSync, statSync } = await import("node:fs");
    const { join } = await import("node:path");
    const root = join(__dirname, "..");
    const found: string[] = [];
    const walk = (dir: string) => {
      for (const name of readdirSync(dir)) {
        const path = join(dir, name);
        if (statSync(path).isDirectory()) walk(path);
        else if (/\.tsx?$/.test(name) && !/\.test\.tsx?$/.test(name) && name !== "partNumbers.ts") {
          readFileSync(path, "utf8").split("\n").forEach((line, index) => {
            for (const match of [...line.matchAll(PART_PLUS_ONE), ...line.matchAll(LIST_PLUS_ONE)]) {
              found.push(`${path.slice(root.length + 1)}:${index + 1}: ${match[0]}`);
            }
          });
        }
      }
    };
    walk(root);
    expect(found).toEqual([]);
  });

  it("catches the forms it is meant to catch", () => {
    const hits = (text: string) => [...text.matchAll(PART_PLUS_ONE), ...text.matchAll(LIST_PLUS_ONE)].length;
    expect(hits("<p>Layer {layer + 1}, head {head + 1}</p>")).toBe(2);
    expect(hits("aria-label={`Position ${i+1}, token ${id}`}")).toBe(1);
    expect(hits('Token <span className="num">{(selected ?? 0) + 1}</span>')).toBe(1);
    expect(hits("rowLabels={Array.from({ length: rows }, (_, i) => `Position ${i}`)}")).toBe(0);
    expect(hits("const next = pieces[position + 1];")).toBe(0);
    expect(hits("Array.from({ length: layers }, (_, i) => i + 1)")).toBe(1);
    expect(hits("Lesson {countNumber(index)} of {lessons.length}")).toBe(0);
  });
});
