import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";
import { NARROW_QUERY } from "../components/useNarrowScreen";

// The shared breakpoints (breakpoints.css) and the widths that stay local to one layout.
// Lightning CSS fails the build on an undefined name; these tests say which name to use.

const SRC = "src";

function stylesheets(dir = SRC): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return stylesheets(path);
    return entry.name.endsWith(".css") ? [path] : [];
  });
}

const sheets = stylesheets().map(path => ({ path: relative(SRC, path), css: readFileSync(path, "utf8") }));
const queries = (css: string) => [...css.matchAll(/@media([^{]*)\{/g)].map(match => match[1]!.trim());

const shared: Record<string, string> = {
  "--small": "(max-width: 40rem)",
  "--phone": "(max-width: 48rem)",
  "--narrow": "(max-width: 60rem)",
};

// A width used by one layout only, with the stylesheets that use it. Adding one here is a
// choice made on purpose; most screens should use a shared name.
const local: Record<string, string[]> = {
  "(max-width: 450px)": ["features/follow/follow.css"],
  "(max-width: 30rem)": ["features/train/trainingLesson.css"],
  "(max-width: 480px)": ["components/LearningFlow.css", "features/ngram/ngram.css", "features/storage/storage.css"],
  "(max-width: 32rem)": ["features/tiny/tiny.css"],
  "(max-width: 34rem)": ["features/microscope/debugger/debugger.css", "features/microscope/microscope.css", "features/microscope/tensors/tensors.css", "features/runs/runs.css"],
  "(max-width: 35rem)": ["features/tokenisers/VocabularyOverview.css"],
  "(max-width: 36rem)": ["features/learning/workspace.css", "features/microscope/targets/targets.css", "features/microscope/tokenFrequencies/tokenFrequencies.css"],
  "(max-width: 37rem)": ["features/microscope/architecture/architecture.css"],
  "(max-width: 38rem)": ["features/knowledge/knowledge.css", "features/tokenisers/tokeniserOrigin.css"],
  "(max-width: 42rem)": ["features/chat/temperatureExperiment.css"],
  "(min-width: 42rem)": ["features/tokenisers/tokenisers.css"],
  "(min-width: 42.001rem)": ["features/chat/temperatureExperiment.css"],
  "(max-width: 700px)": ["features/knowledge/practice/practice.css"],
  "(max-width: 44rem)": ["features/datasets/processor.css", "features/embeddings/scratch.css", "features/knowledge/practice/practice.css", "features/microscope/timeline/savedPlayback.css", "features/train/train.css"],
  "(max-width: 45rem)": ["features/chat/ReplyPlayback.css", "features/outpostChat/outpostChat.css", "features/recorder/recorder.css", "features/tokenisers/compare/compare.css"],
  "(max-width: 46rem)": ["features/runs/runs.css"],
  "(max-width: 760px)": ["features/knowledge/changedNote/changedNote.css"],
  "(max-width: 47.99rem)": ["features/runs/runs.css"],
  "(max-width: 800px)": ["features/follow/follow.css"],
  "(max-width: 52rem)": ["features/tokenisers/VocabularyOverview.css"],
  "(max-width: 56rem)": ["features/microscope/tensors/tensors.css"],
  "(max-width: 58rem)": ["features/map/map.css"],
  "(min-width: 62rem)": ["features/tokenisers/tokeniserOrigin.css"],
  "(max-width: 64rem)": ["features/guides/guides.css", "features/train/TrainingDiagrams.css", "features/train/train.css"],
  "(min-width: 64rem)": ["features/agents/agents.css", "features/train/train.css"],
  "(min-width: 1100px)": ["features/datasets/build-report.css"],
  "(min-width: 72rem)": ["features/embeddings/corpus.css"],
  "(max-width: 74rem)": ["features/microscope/microscope.css"],
  "(min-width: 75rem)": ["features/chat/ReplyWalkthrough.css"],
  "(max-width: 80rem)": ["features/explore/walkthrough.css"],
  "(min-width: 80rem)": ["app/Layout.css"],
};

describe("breakpoints", () => {
  it("defines the three shared names, and the scripts' phone query is the same one", () => {
    const css = readFileSync(join(SRC, "app/breakpoints.css"), "utf8");
    const defined = Object.fromEntries([...css.matchAll(/@custom-media\s+(--[a-z-]+)\s+([^;]+);/g)].map(match => [match[1], match[2]!.trim()]));
    expect(defined).toEqual(shared);
    // Nothing else in it, so importing it adds no rules.
    expect(css.replace(/\/\*[\s\S]*?\*\//g, "").replace(/@custom-media[^;]+;/g, "").trim()).toBe("");
    expect(NARROW_QUERY).toBe(shared["--phone"]);
  });

  it("names a shared width instead of writing it out", () => {
    const written = sheets.flatMap(({ path, css }) => queries(css)
      .filter(query => Object.values(shared).some(width => query.includes(width)) || query.includes("48.0625rem"))
      .map(query => `${path}: @media ${query}`));
    expect(written, "use (--small), (--phone), (--narrow) or not (--phone) from app/breakpoints.css").toEqual([]);
  });

  it("writes the other side of a width with not, never a width a sixteenth of a rem off it", () => {
    // `not (--phone)` or `not (max-width: 58rem)`, not `(min-width: 48.0625rem)`: the
    // offset leaves a gap between the two sides at a fractional width, and hides which
    // width it means.
    const offset = sheets.flatMap(({ path, css }) => queries(css)
      .filter(query => /\d\.(0625|9375)rem/.test(query))
      .map(query => `${path}: @media ${query}`));
    expect(offset).toEqual([]);
  });

  it("imports breakpoints.css wherever a stylesheet uses a shared name", () => {
    const missing = sheets
      .filter(({ path, css }) => path !== "app/breakpoints.css" && queries(css).some(query => /\(--[a-z-]+\)/.test(query)))
      .filter(({ css }) => !/@import "(\.\.?\/)+(app\/)?breakpoints\.css";/.test(css))
      .map(({ path }) => path);
    expect(missing).toEqual([]);
  });

  it("keeps each other width to the layouts listed for it", () => {
    const found: Record<string, Set<string>> = {};
    for (const { path, css } of sheets) {
      for (const query of queries(css)) {
        for (const [width] of query.matchAll(/\((?:min|max)-width:\s*[0-9.]+(?:rem|px)\)/g)) {
          (found[width] ??= new Set()).add(path);
        }
      }
    }
    const asLists = Object.fromEntries(Object.entries(found).map(([width, paths]) => [width, [...paths].sort()]));
    expect(asLists, "a new width: use a shared name from app/breakpoints.css, or list it here on purpose").toEqual(local);
  });
});
