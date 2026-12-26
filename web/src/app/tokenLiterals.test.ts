/**
 * DESIGN.md: a token for every colour and size. Stylesheets are written with tokens; this
 * reads the components' TSX, where a literal slips in through an SVG attribute or an
 * inline style (lab-veg found `fontSize="10"` and an accent fill on a chart mark).
 *
 * - A font size in TSX is a token: `fontSize` and `font-size` take `var(--text-…)` or
 *   nothing; better, a class sets the type in a stylesheet.
 * - A colour in an SVG colour attribute or an inline style's colour property is a token
 *   (`var(--…)`, alone or mixed), or `none`, `currentColor`, `transparent`, `inherit`.
 *   A hex colour, a colour function such as `rgb()` or a named colour there fails.
 *
 * Tests are not read: their fixtures are data. A case left on purpose goes in `LEFT` with
 * its reason; a new case fails the first test, and a listed case that no longer occurs
 * fails the second, so take it off the list. The list can only shrink.
 */
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

const SRC = "src";

function components(dir = SRC): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return components(path);
    return entry.name.endsWith(".tsx") && !entry.name.endsWith(".test.tsx") ? [path] : [];
  });
}

/** `<file>: <the literal as written>` for each case left on purpose, with its reason. None now. */
const LEFT: Record<string, string> = {};

const HEX = /#[0-9a-fA-F]{3,8}\b/;
const COLOUR_FUNCTION = /(?<![\w-])(?:rgba?|hsla?|hwb|oklab|oklch)\(/;
const NAMED = /(?<![\w-])(?:white|black|red|green|blue|yellow|orange|purple|pink|brown|gr[ae]y|silver|navy|teal|maroon|olive|lime|aqua|fuchsia|cyan|magenta|gold)(?![\w-])/i;
const ALLOWED = /^(?:none|currentColor|transparent|inherit)$/;

/** True when a colour value is written as a literal rather than from tokens. */
function literalColour(value: string): boolean {
  const trimmed = value.trim();
  if (ALLOWED.test(trimmed)) return false;
  return HEX.test(trimmed) || COLOUR_FUNCTION.test(trimmed) || NAMED.test(trimmed.replace(/var\(--[\w-]+\)/g, ""));
}

const SVG_COLOUR_ATTRIBUTE = /\b(fill|stroke|stopColor|floodColor|lightingColor|color)=(?:"([^"]*)"|\{\s*["'`]([^"'`]*)["'`]\s*\})/g;
const STYLE_COLOUR = /\b(color|background|backgroundColor|borderColor|outlineColor|caretColor|accentColor|fill|stroke)\s*:\s*["'`]([^"'`]*)["'`]/g;
const FONT_SIZE = /\b(?:fontSize|font-size)\s*[=:]\s*(?:\{\s*)?(["'`]?)([^"'`},;]*)\1/g;

/** Every literal font size and colour in one file's text, as `<file>: <literal>`. */
function literalsIn(path: string, text: string): string[] {
  const found: string[] = [];
  for (const match of text.matchAll(FONT_SIZE)) {
    if (!/^var\(--text-[\w-]+\)$/.test(match[2]!.trim())) found.push(`${path}: ${match[0]}`);
  }
  for (const match of text.matchAll(SVG_COLOUR_ATTRIBUTE)) {
    if (literalColour(match[2] ?? match[3] ?? "")) found.push(`${path}: ${match[0]}`);
  }
  for (const match of text.matchAll(STYLE_COLOUR)) {
    if (literalColour(match[2]!)) found.push(`${path}: ${match[0]}`);
  }
  return found;
}

const found = components().flatMap((path) => literalsIn(relative(SRC, path), readFileSync(path, "utf8")));

describe("token literals in TSX", () => {
  it("has no literal font size or colour beyond those left on purpose", () => {
    expect(found.filter((one) => !(one in LEFT))).toEqual([]);
  });

  it("lists only cases that still occur", () => {
    expect(Object.keys(LEFT).filter((one) => !found.includes(one))).toEqual([]);
  });

  it("catches the literals it is for, and passes tokens", () => {
    expect(literalsIn("a.tsx", `<g fontSize="10">`)).toEqual([`a.tsx: fontSize="10"`]);
    expect(literalsIn("a.tsx", `<g fontSize={10}>`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `style={{ fontSize: 12 }}`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `style={{ fontSize: "0.8rem" }}`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `style={{ fontSize: "var(--text-sm)" }}`)).toEqual([]);
    expect(literalsIn("a.tsx", `<circle fill="#fff" />`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `<circle fill={"rgb(0, 0, 0)"} />`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `<line stroke="white" />`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `style={{ background: "#eee" }}`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `style={{ color: "1px solid red" }}`)).toHaveLength(1);
    expect(literalsIn("a.tsx", `<circle fill="var(--series-2)" stroke="none" />`)).toEqual([]);
    expect(literalsIn("a.tsx", `<rect fill="transparent" /><path stroke="currentColor" />`)).toEqual([]);
    expect(literalsIn("a.tsx", "style={{ background: `color-mix(in srgb, var(--diagram-input) 12%, var(--surface-panel))` }}")).toEqual([]);
    expect(literalsIn("a.tsx", "style={{ fill: `var(--series-${colour})` }}")).toEqual([]);
    expect(literalsIn("a.tsx", `<a href="#add">The red hen</a>`)).toEqual([]);
  });
});
