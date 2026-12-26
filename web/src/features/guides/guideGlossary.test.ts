import type { Link, Parent, Root } from "mdast";
import remarkGfm from "remark-gfm";
import remarkParse from "remark-parse";
import { unified } from "unified";
import { expect, it } from "vitest";
import { catalogue } from "./catalogue";
import { linkGlossary, SENSE_GUIDES } from "../../content/guideGlossary";

function links(text: string, sourcePath: string): string[] {
  const tree = unified().use(remarkParse).use(remarkGfm).parse(text) as Root;
  linkGlossary(tree, sourcePath);
  const found: string[] = [];
  const visit = (parent: Parent) => {
    for (const node of parent.children) {
      if (node.type === "link") found.push(`${(node as Link).children.map(c => ("value" in c ? c.value : "")).join("")} -> ${decodeURIComponent(node.url.split("#")[1] ?? "")}`);
      else if ("children" in node) visit(node as Parent);
    }
  };
  visit(tree);
  return found;
}

it("links an everyday word only in the guides that use it in the glossary's sense", () => {
  const prose = "Pick a key position. Each kind of sample has an ID.";
  expect(links(prose, "docs/concepts/attention.md")).toEqual(["key -> key"]);
  expect(links(prose, "docs/adding-a-model-kind.md")).toEqual(["kind -> model-kind-kind"]);
  expect(links(prose, "docs/reproduce-by-hand.md")).toEqual(["key -> key", "sample -> sample", "ID -> token-id-id"]);
  // The fleet guide's key is a fleet key, its kind a sort, its id a key's short id.
  expect(links(prose, "docs/concepts/a-fleet-of-machines.md")).toEqual([]);
});

it("still links the full name of an entry whose short name is an everyday word", () => {
  expect(links("A run ID is not a token ID, and a model kind is set per run.", "docs/architecture.md"))
    .toEqual(["run -> run", "token ID -> token-id-id", "model kind -> model-kind-kind"]);
});

it("names only guides that exist and use the word", () => {
  const texts = new Map(catalogue.flatMap(group => group.entries).map(entry => [entry.sourcePath, entry.text]));
  for (const [term, paths] of Object.entries(SENSE_GUIDES)) {
    for (const path of paths) {
      expect(texts.has(path), `${term}: ${path}`).toBe(true);
      expect(new RegExp(`\\b${term}\\b`, "i").test(texts.get(path) ?? ""), `${term}: ${path}`).toBe(true);
    }
  }
});
