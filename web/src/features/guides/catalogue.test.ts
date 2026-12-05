import type { Root, RootContent } from "mdast";
import { matchRoutes } from "react-router";
import { expect, it } from "vitest";
import { appRoutes } from "../../app/routes";
import { allTopics } from "../../content/explain";
import { explainGuides } from "../../content/explainGuides";
import { catalogue, findGuide, readerPaths } from "./catalogue";
import guideGroups from "./guideCatalogue.json";
import { findSource } from "./guideAssets";
import { guideHeadings, parseGuide } from "./guideHeadings";
import { guideForScreen, guideForSettings } from "./guideSlugs";
import { resolveGuideLink } from "./links";

function guideNodes(tree: Root): RootContent[] {
  const walk = (node: RootContent): RootContent[] =>
    "children" in node ? [node, ...node.children.flatMap(walk)] : [node];
  return tree.children.flatMap(walk);
}

const entries = catalogue.flatMap(group => group.entries);
const anchors = new Map(entries.map(entry => [entry.slug, new Set(guideHeadings(entry.text).map(item => item.id))]));

async function targetProblem(href: string): Promise<string | undefined> {
  const url = new URL(href, "http://127.0.0.1");
  const anchor = decodeURIComponent(url.hash.slice(1));
  const { pathname } = url;
  if (pathname.startsWith("/guides/source/")) {
    const path = pathname.slice("/guides/source/".length).split("/").map(decodeURIComponent).join("/");
    const load = findSource(path);
    if (!load) return "source is outside the catalogue";
    if (!anchor) return undefined;
    const text = await load();
    if (path.endsWith(".md") && guideHeadings(text).some(heading => heading.id === anchor)) return undefined;
    const match = /^L([1-9]\d*)(?:-L([1-9]\d*))?$/.exec(anchor);
    if (match && Number(match[1]) <= Number(match[2] ?? match[1]) &&
      Number(match[2] ?? match[1]) <= text.replace(/\n$/, "").split(/\r?\n/).length) return undefined;
    return "source line or heading is missing";
  }
  if (pathname.startsWith("/guides/")) {
    const slug = decodeURIComponent(pathname.slice("/guides/".length));
    if (!findGuide(slug)) return "guide is outside the catalogue";
    if (anchor && !anchors.get(slug)?.has(anchor)) return "guide heading is missing";
    return undefined;
  }
  const route = matchRoutes(appRoutes, pathname)?.at(-1)?.route;
  if (!route || route.path === "*") return "screen is missing";
}

it("has one catalogue entry and unique address for every reader file", () => {
  expect(entries.map(entry => entry.sourcePath).sort()).toEqual(readerPaths.slice().sort());
  expect(new Set(entries.map(entry => entry.slug)).size).toBe(entries.length);
});

it("bundles every path guideCatalogue.json lists, so no listed guide is silently dropped", () => {
  // catalogue.ts skips a listed path whose file the glob in TEXTS did not pick up.
  const listed = guideGroups.flatMap(group => group.paths);
  expect(listed.filter(path => !readerPaths.includes(path))).toEqual([]);
});

it("resolves rendered guide, source, image and lab screen destinations", async () => {
  const problems: string[] = [];
  for (const entry of entries) {
    const nodes = guideNodes(parseGuide(entry.text));
    const definitions = new Map(nodes.flatMap(node => node.type === "definition" ? [[node.identifier, node.url]] : []));
    for (const node of nodes) {
      const direct = node.type === "link" || node.type === "image";
      const indirect = node.type === "linkReference" || node.type === "imageReference";
      if (!direct && !indirect) continue;
      const target = direct ? node.url : definitions.get(node.identifier);
      const image = node.type === "image" || node.type === "imageReference";
      const link = resolveGuideLink(entry.sourcePath, target, image);
      const problem = link.kind === "unavailable" ? "unavailable target"
        : link.kind === "route" ? await targetProblem(link.href) : undefined;
      if (problem) problems.push(`${entry.sourcePath}:${node.position?.start.line}: ${target} (${problem})`);
    }
  }
  const screenHelp = [...Object.entries(guideForScreen), ...Object.entries(guideForSettings)];
  for (const [screen, href] of screenHelp) {
    const problem = await targetProblem(href);
    if (problem) problems.push(`${screen}: ${href} (${problem})`);
  }
  expect(problems).toEqual([]);
});

it("resolves a local reader guide for every help topic", async () => {
  expect(Object.keys(explainGuides).sort()).toEqual([...allTopics].sort());
  const problems = await Promise.all(allTopics.map(async topic => {
    const { href } = explainGuides[topic];
    const problem = await targetProblem(href);
    return problem ? `${topic}: ${href} (${problem})` : null;
  }));
  expect(problems.filter(Boolean)).toEqual([]);
});
