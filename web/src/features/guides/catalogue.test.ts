import type { Root, RootContent } from "mdast";
import { matchRoutes } from "react-router";
import { expect, it } from "vitest";
import { appRoutes } from "../../app/routes";
import { allTopics } from "../../content/explain";
import { explainGuides } from "../../content/explainGuides";
import { catalogue, findGuide, readerPaths } from "./catalogue";
import guideGroups from "./guideCatalogue.json";
import { findSource } from "./guideAssets";
import { collectGuideHeadings, guideHeadings, guideTitle, headingLinesSuffice, outlineHeadings, parseGuide, type GuideHeading } from "../../content/guideHeadings";
import glossary from "../../../../docs/glossary.md?raw";
import { guideForScreen, guideForSettings } from "../../content/guideSlugs";
import { resolveGuideLink } from "./links";

function guideNodes(tree: Root): RootContent[] {
  const walk = (node: RootContent): RootContent[] =>
    "children" in node ? [node, ...node.children.flatMap(walk)] : [node];
  return tree.children.flatMap(walk);
}

const entries = catalogue.flatMap(group => group.entries);

// Parsing all reader Markdown (about 2 MB) takes about two seconds on a fast machine, so
// each guide is parsed at most once here, when a case first needs its tree or its headings.
const parsed = new Map<string, { tree: Root; headings: GuideHeading[] }>();
function parsedGuide(slug: string) {
  let result = parsed.get(slug);
  if (!result) {
    const tree = parseGuide(findGuide(slug)?.text ?? "");
    result = { tree, headings: collectGuideHeadings(tree) };
    parsed.set(slug, result);
  }
  return result;
}
const sources = new Map<string, Promise<{ text: string; headings: Set<string> }>>();
function sourceText(path: string, load: () => Promise<string>) {
  let result = sources.get(path);
  if (!result) {
    result = load().then(text => ({
      text, headings: new Set(path.endsWith(".md") ? guideHeadings(text).map(heading => heading.id) : []),
    }));
    sources.set(path, result);
  }
  return result;
}

async function targetProblem(href: string): Promise<string | undefined> {
  const url = new URL(href, "http://127.0.0.1");
  const anchor = decodeURIComponent(url.hash.slice(1));
  const { pathname } = url;
  if (pathname.startsWith("/guides/source/")) {
    const path = pathname.slice("/guides/source/".length).split("/").map(decodeURIComponent).join("/");
    const load = findSource(path);
    if (!load) return "source is outside the catalogue";
    if (!anchor) return undefined;
    const { text, headings } = await sourceText(path, load);
    if (headings.has(anchor)) return undefined;
    const match = /^L([1-9]\d*)(?:-L([1-9]\d*))?$/.exec(anchor);
    if (match && Number(match[1]) <= Number(match[2] ?? match[1]) &&
      Number(match[2] ?? match[1]) <= text.replace(/\n$/, "").split(/\r?\n/).length) return undefined;
    return "source line or heading is missing";
  }
  if (pathname.startsWith("/guides/")) {
    const slug = decodeURIComponent(pathname.slice("/guides/".length));
    if (!findGuide(slug)) return "guide is outside the catalogue";
    if (anchor && !parsedGuide(slug).headings.some(heading => heading.id === anchor)) return "guide heading is missing";
    return undefined;
  }
  const route = matchRoutes(appRoutes, pathname)?.at(-1)?.route;
  if (!route || route.path === "*") return "screen is missing";
}

it("has one catalogue entry and unique address for every reader file", () => {
  expect(entries.map(entry => entry.sourcePath).sort()).toEqual(readerPaths.slice().sort());
  expect(new Set(entries.map(entry => entry.slug)).size).toBe(entries.length);
});

it("reads a guide's title from its top as a full parse would", () => {
  const cases = [
    "# Plain *title*\n\nText.",
    "Setext title\n===\n\n# Later",
    "```python\n# a comment\n```\n\n## Section\n\n# Real title",
    "> # Quoted title\n\n# Second",
    "Text only, with no heading.",
    "",
  ];
  for (const text of cases) {
    expect(guideTitle(text), text).toBe(guideHeadings(text).find(heading => heading.level === 1)?.title);
  }
  expect(guideTitle(cases[2] ?? "")).toBe("Real title");
});

it("reads a document's headings from its heading lines as a full parse would", () => {
  const cases = [
    "# Title\n\nText with a #hash.\n\n### Term (alias, other)\n\nMore.\n\n### Term (alias, other)\n",
    "## `code` and *emphasis* [link](https://example.org)\n\n  ### Indented #\n\n#\n",
    "Setext title\n===\n\n# Later",
    "Text\n---\n\n# Later",
    "```python\n# a comment\n```\n\n## Section",
    "~~~\n# a comment\n~~~\n\n## Section",
    "<details>\n\n# Inside HTML\n\n</details>",
    "> # Quoted title\n\n# Second",
    "- # Listed title\n1. # Numbered title\n\n# Third",
    "# [Defined]\n\n[defined]: https://example.org\n",
    "# Note[^1]\n\n[^1]: A footnote.\n",
    "####### Seven\n\n#Tight\n\n# Real",
    "# Windows\r\n\r\nText\r\n\r\n## Lines\r\n",
    "",
    glossary,
  ];
  for (const text of cases) expect(outlineHeadings(text), text.slice(0, 80)).toEqual(guideHeadings(text));
  // Structure that only a full parse reads right: a fence or HTML block opened on a list or
  // quote line, a link definition inside a list or quote, and an empty heading ended by "\r\n".
  const containers = [
    "- ```\n  # a comment\n  ```\n\n## Section",
    "> ~~~\n> # a comment\n> ~~~\n\n## Section",
    "1. <div>\n\n   # Inside HTML\n\n   </div>\n\n## Section",
    "# [Defined]\n\n- [defined]: https://example.org\n",
    "# [Quoted]\n\n> [quoted]: https://example.org\n",
    "# Title\r\n\r\n#\r\nText\r\n",
  ];
  for (const text of containers) {
    expect(headingLinesSuffice(text), text).toBe(false);
    expect(outlineHeadings(text), text).toEqual(guideHeadings(text));
  }
  // The glossary, which every screen's glossary links read, takes the quick reading.
  expect(headingLinesSuffice(glossary)).toBe(true);
  expect(headingLinesSuffice(cases[0] ?? "")).toBe(true);
  for (const text of cases.slice(2, 12)) expect(headingLinesSuffice(text), text).toBe(false);
});

it("bundles every path guideCatalogue.json lists, so no listed guide is silently dropped", () => {
  // catalogue.ts skips a listed path whose file the glob in TEXTS did not pick up.
  const listed = guideGroups.flatMap(group => group.paths);
  expect(listed.filter(path => !readerPaths.includes(path))).toEqual([]);
});

// One case per contents group keeps each case's share of the parsing bounded and shows
// which group grew if the check slows down. Together they check every link in every guide.
// The first case also loads the Markdown parser: 2.5 s with the machine heavily loaded,
// so each case may take up to PARSE_SECONDS, an upper bound a passing case never waits for.
const PARSE_SECONDS = 30_000;
it.each(catalogue.map(group => [group.title, group.entries] as const))(
  "resolves rendered guide, source, image and lab screen destinations in %s", async (_title, groupEntries) => {
    const problems: string[] = [];
    for (const entry of groupEntries) {
      const { tree, headings } = parsedGuide(entry.slug);
      // catalogue.ts reads the title from the top of the text only; it must match the full parse.
      expect(entry.title, entry.sourcePath).toBe(headings.find(heading => heading.level === 1)?.title ?? entry.sourcePath);
      const nodes = guideNodes(tree);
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
    expect(problems).toEqual([]);
  }, PARSE_SECONDS);

it("resolves every screen's and setting's help link", async () => {
  const problems: string[] = [];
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
