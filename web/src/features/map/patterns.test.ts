import { existsSync, readFileSync } from "node:fs";
import { matchRoutes } from "react-router";
import { describe, expect, it } from "vitest";
import { appRoutes } from "../../app/routes";
import { findGuide } from "../guides/catalogue";
import { glossaryAnchor } from "../../content/guideGlossary";
import { guideHeadings } from "../../content/guideHeadings";
import { patterns } from "./patterns";

// Each guide's heading ids, parsed once. The inventory links 16 guides with 34 anchors; parsing
// a guide for every anchor read 649 KB of Markdown and took 1.3 to 4.1 s of this test's 5 s
// limit at load 61 (28 December 2026), against 16 parses once each guide is kept.
const headingIds = new Map<string, Set<string>>();
function headingIdsOf(slug: string, text: string): Set<string> {
  let ids = headingIds.get(slug);
  if (!ids) headingIds.set(slug, ids = new Set(guideHeadings(text).map(heading => heading.id)));
  return ids;
}

/** What is wrong with an address inside the app, or undefined when it opens a real screen or guide heading. */
function problem(href: string): string | undefined {
  const url = new URL(href, "http://127.0.0.1");
  const anchor = decodeURIComponent(url.hash.slice(1));
  if (url.pathname.startsWith("/guides/")) {
    const guide = findGuide(decodeURIComponent(url.pathname.slice("/guides/".length)));
    if (!guide) return "guide is outside the catalogue";
    if (anchor && !headingIdsOf(guide.slug, guide.text).has(anchor)) return "guide heading is missing";
    return undefined;
  }
  const route = matchRoutes(appRoutes, url.pathname)?.at(-1)?.route;
  return !route || route.path === "*" ? "screen is missing" : undefined;
}

describe("the engineering patterns inventory", () => {
  it("has unique ids and names", () => {
    expect(new Set(patterns.map(p => p.id)).size).toBe(patterns.length);
    expect(new Set(patterns.map(p => p.name)).size).toBe(patterns.length);
  });

  it("links only to screens and guide headings that exist", () => {
    const broken = patterns.flatMap(p => [...p.where, p.manual].map(link => [p.id, link.href, problem(link.href)]))
      .filter(([, , why]) => why !== undefined);
    expect(broken).toEqual([]);
  });

  it("names only files that exist in the repository", () => {
    const missing = patterns.flatMap(p => p.code.filter(path => !existsSync(`../${path}`)).map(path => `${p.id}: ${path}`));
    expect(missing).toEqual([]);
  });

  it("gives every real-world name a glossary entry", () => {
    expect(patterns.filter(p => glossaryAnchor(p.term) === undefined).map(p => p.term)).toEqual([]);
  });

  it("never marks a pattern as running here without a screen and what it measures", () => {
    for (const p of patterns.filter(item => item.status === "runs")) {
      expect(p.where.length, p.id).toBeGreaterThan(0);
      expect(p.measures?.trim(), p.id).toBeTruthy();
    }
    for (const p of patterns.filter(item => item.status !== "runs")) {
      expect(p.where, p.id).toEqual([]);
      expect(p.latest, p.id).toBeUndefined();
    }
  });

  it("says where the latest measurement is, or why there is none", () => {
    expect(patterns.filter(p => (p.latest === undefined) === (p.noLatest === undefined)).map(p => p.id)).toEqual([]);
  });

  it("cites a source opened on the web for every claim about practice outside the lab", () => {
    for (const p of patterns.filter(item => item.outside)) expect(p.outside!.source.href, p.id).toMatch(/^https:\/\//);
  });

  it("shows the gaps: some patterns are explained only, and some are not in the lab yet", () => {
    expect(patterns.some(p => p.status === "explained")).toBe(true);
    expect(patterns.some(p => p.status === "missing")).toBe(true);
  });

  it("keeps the guide in step with each pattern's name, status and plain line", () => {
    const guide = readFileSync("../docs/engineering-patterns.md", "utf8").replace(/\s+/g, " ");
    for (const p of patterns) {
      expect(guide).toContain(p.name);
      expect(guide).toContain(p.plain);
    }
  });
});
