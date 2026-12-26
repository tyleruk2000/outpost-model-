import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

// A data table is the shared .data-table (controls.css, DESIGN.md "Tables"). A feature
// stylesheet that sets up a table of its own (border-collapse) is one of the four that are
// not data tables; another one is a choice made on purpose.

function stylesheets(dir = "src"): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return stylesheets(path);
    return entry.name.endsWith(".css") ? [path] : [];
  });
}

function components(dir = "src"): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return components(path);
    return entry.name.endsWith(".tsx") && !entry.name.endsWith(".test.tsx") ? [path] : [];
  });
}

describe("tables", () => {
  it("makes every table a .data-table or one of the four that are not, so none shows the browser's own table", () => {
    // A table's own class names one of the four looks that are not data tables
    // (DESIGN.md, Tables); any other table, with a class or without one, is a .data-table.
    const own = /className=[^>]*\b(data-table|switch-grid|targets-table|tiny-[a-z-]+)\b/;
    const bare = components()
      .filter(path => [...readFileSync(path, "utf8").matchAll(/<table(?=[\s>])[^>]*>/g)].some(([tag]) => !own.test(tag)))
      .map(path => relative("src", path))
      .sort();
    // The Tiny laboratory's calculation grids (.tiny-lab table) and Markdown tables in a
    // guide (.guide-markdown table) are styled by their container.
    expect(bare, "use .data-table (and .teaching-table for a visible caption)").toEqual([
      "features/guides/GuideMarkdown.tsx",
      "features/tiny/DescentIllustration.tsx",
      "features/tiny/TinyRelationships.tsx",
      "features/tiny/TinyTeaching.tsx",
      "features/tiny/TinyVisualsPrediction.tsx",
      "features/tiny/TinyVisualsTensor.tsx",
    ]);
  });

  it("leaves table set-up to .data-table, apart from the four tables that are not data tables", () => {
    const own = stylesheets()
      .filter(path => readFileSync(path, "utf8").includes("border-collapse"))
      .map(path => relative("src", path))
      .sort();
    expect(own, "use .data-table (and .teaching-table for a visible caption)").toEqual([
      "app/controls.css",
      "features/explore/attribution.css",
      "features/guides/guides.css",
      "features/microscope/targets/targets.css",
      "features/tiny/tiny.css",
    ]);
  });
});
