import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

// What is chosen has one look (DESIGN.md, Buttons): .button and .selectable take the on
// state, .selectable-card its surface and edge (base.css), and a data table's chosen row
// the selected surface (controls.css). A feature rule that paints its own chosen look
// (a background, an edge, an ink or a weight on a pressed, current or selected element) is one of those
// listed below, kept on purpose; another one is a choice made on purpose.

function stylesheets(dir = "src"): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return stylesheets(path);
    return entry.name.endsWith(".css") ? [path] : [];
  });
}

const SHARED = ["app/base.css", "app/controls.css"];
const STATE = /aria-pressed|aria-current|aria-selected|data-selected/;
const PAINTS = /(^|[;\s])(background(-color)?|border(-color)?|border-block-end-color|fill|stroke|color|font-weight)\s*:/;

function ownChosenLooks(): string[] {
  return stylesheets().flatMap(path => {
    const name = relative("src", path);
    if (SHARED.includes(name)) return [];
    const css = readFileSync(path, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
    return [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)]
      .filter(([, selector, body]) => STATE.test(selector!) && !/:not\(\[aria-current\]\)|:not\(:disabled, \[aria-current\]\)/.test(selector!) && PAINTS.test(body!))
      .map(([, selector]) => `${name}: ${selector!.replace(/\s+/g, " ").trim()}`);
  }).sort();
}

describe("selected states", () => {
  it("leaves the chosen look to the shared rules, apart from the looks kept on purpose", () => {
    expect(ownChosenLooks(), "add .selectable, .selectable-card or a .data-table row state instead").toEqual([
      // The header's theme switch and the menu: the app frame's own marks (DESIGN.md, Navigation).
      "app/Layout.css: .nav-link[aria-current=\"page\"]",
      "app/Layout.css: .nav-link[aria-current=\"page\"]::before",
      "app/Layout.css: .theme-switch__option[aria-pressed=\"true\"]",
      // A selected code line keeps its side rule as a mark (DESIGN.md, Cards).
      "components/CodeExcerpt.css: .code-excerpt__row[data-selected]",
      "components/CodeExcerpt.css: .source-listing__gutter > [data-selected]",
      // Marks in a drawing (SVG fills and strokes) or a chart.
      "features/agents/agents.css: .ag-node[role=\"button\"]:focus-visible .ag-node__box, .ag-node[aria-current=\"step\"] .ag-node__box",
      "features/classic/classic.css: .classic-outline__item[aria-selected=\"true\"] > .classic-outline__text",
      // Underlined tabs.
      "features/datasets/datasets.css: .dataset-views a[aria-current=\"page\"]",
      // A forecast's choice is a card button whose edge stays neutral.
      "features/downloads/downloads.css: .dl-forecast-pick[aria-pressed=\"true\"]",
      // A card holding the grade chosen, and the grading card that undoes it.
      "features/embeddings/corpus.css: .corpus-card:has([aria-pressed=\"true\"])",
      "features/embeddings/corpus.css: .grading-card.corpus-card:has([aria-pressed=\"true\"])",
      // Points in the knowledge base's projection, a segment of the prompt in its own
      // kind's colour, and the number mark inside the current stage.
      "features/knowledge/knowledge.css: .kb-projection-point:focus-visible .kb-projection-dot, .kb-projection-point[aria-pressed=\"true\"] .kb-projection-dot",
      "features/knowledge/knowledge.css: .kb-projection-point[aria-pressed=\"true\"] .kb-projection-ring",
      "features/knowledge/knowledge.css: .kb-segment-text[data-selected=\"true\"], .kb-segment-control[aria-pressed=\"true\"]",
      "features/knowledge/knowledge.css: .kb-stage[aria-current] .kb-step",
      "features/knowledge/practice/practice.css: .kb-rank-links path[data-selected=\"true\"]",
      "features/knowledge/practice/practice.css: .kb-rank-node[aria-pressed=\"true\"], .kb-rank-omitted[data-selected=\"true\"]",
      // The tokeniser lesson's diagram of where a token came from.
      "features/learn/tokeniserLesson.css: .lesson-origin-chart [data-selected] circle",
      "features/learn/tokeniserLesson.css: .lesson-origin-node[aria-pressed=\"true\"]",
      "features/learn/tokeniserLesson.css: .lesson-origin-pair[aria-pressed=\"true\"]",
      "features/learn/tokeniserLesson.css: .lesson-origin-pair[aria-pressed=\"true\"] .lesson-origin-pair__track i",
      // A name in a table row or a list of steps that reads as a link until it is the one
      // shown, then as plain bold text (its row takes the selected surface).
      "features/map/map.css: .patterns__row-button[aria-pressed=\"true\"]",
      "features/map/map.css: .patterns__row-button[aria-pressed=\"true\"]::before",
      "features/map/map.css: .stack-map__layer[aria-pressed=\"true\"] .stack-map__face",
      "features/microscope/architecture/architecture.css: .architecture-spatial-map__face[data-selected=\"true\"]",
      "features/microscope/embeddings/embeddings.css: .embedding-plot__piece:is(:hover, [data-selected=\"true\"]) .embedding-plot__point",
      // The open view's title is bold; the rest of the link keeps its weight.
      "features/microscope/microscope.css: .microscope-index__link[aria-current=\"page\"] .microscope-index__title",
      "features/microscope/prompt/prompt.css: .prompt-connections__keys [aria-pressed=\"true\"]",
      "features/microscope/prompt/prompt.css: .prompt-percentages [aria-pressed=\"true\"]",
      // The causal access matrix, not a data table (DESIGN.md, Tables).
      "features/microscope/targets/targets.css: .targets-piece[data-variant=\"target\"][data-selected=\"true\"]",
      "features/microscope/targets/targets.css: .targets-position[aria-pressed=\"true\"]",
      "features/microscope/targets/targets.css: .targets-position[aria-pressed=\"true\"] .targets-connector",
      // The recorder's own menu, in the recorder's section colour.
      "features/recorder/recorder.css: .rec-nav a:is(:hover, [aria-current=\"page\"])",
      "features/recorder/recorder.css: .rec-nav a[aria-current=\"page\"]",
      // Names that read as links until chosen, as in the patterns table above.
      "features/runs/runs.css: .layers__choose[aria-pressed=\"true\"]",
      "features/runs/runs.css: .one-step-nav__stages a[aria-current=\"step\"]",
      // The Tiny laboratory keeps its own look (DESIGN.md, Tables).
      "features/tiny/tiny.css: .tiny-lab .tiny-view-button[aria-pressed=true]",
      "features/tiny/tiny.css: .tiny-network__node:hover,.tiny-network__node[aria-pressed=true]",
      "features/tiny/tiny.css: .tiny-token[aria-pressed=true]",
      // A bar in the vocabulary chart, with its side rule as a mark.
      "features/tokenisers/VocabularyOverview.css: .vocabulary-overview__bar[aria-pressed=\"true\"]",
      // Underlined tabs.
      "features/train/train.css: .train-tabs__tab[aria-current=\"page\"]",
    ]);
  });
});
