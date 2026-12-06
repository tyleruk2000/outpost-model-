import type { Parent, Root, RootContent } from "mdast";
import glossary from "../../../../docs/glossary.md?raw";
import { outlineHeadings } from "./guideHeadings";

const aliases = new Map<string, string>();
for (const { title, id, level } of outlineHeadings(glossary)) {
  if (level !== 3) continue;
  const [name, rest] = title.split(/ \((?=[^()]*\)$)/);
  for (const entry of [name ?? "", ...(rest?.slice(0, -1).split(",") ?? [])]) {
    const term = entry.trim().toLowerCase();
    // One-letter variables otherwise link to ordinary words like “a” in prose.
    if (term.length > 1 && !aliases.has(term)) aliases.set(term, id);
  }
}
/** The heading id of the glossary entry a term is the name or an alias of, if any. */
export function glossaryAnchor(term: string): string | undefined {
  return aliases.get(term.trim().toLowerCase());
}

const alternatives = [...aliases.keys()].sort((a, b) => b.length - a.length)
  .map(term => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
const pattern = new RegExp(`(?<![\\p{L}\\p{N}_-])(?:${alternatives})(?![\\p{L}\\p{N}_-])`, "giu");

/** Link a term on its first prose occurrence. Author links and code are left alone. */
export function linkGlossary(tree: Root, sourcePath: string): void {
  if (sourcePath === "docs/glossary.md") return;
  const seen = new Set<string>();
  const linkText = (value: string): RootContent[] => {
    let previous = 0;
    const children: RootContent[] = [];
    for (const match of value.matchAll(pattern)) {
      const term = match[0];
      const id = aliases.get(term.toLowerCase());
      if (!id || seen.has(id)) continue;
      seen.add(id);
      if (previous < match.index) children.push({ type: "text", value: value.slice(previous, match.index) });
      children.push({
        type: "link",
        url: `${"../".repeat(sourcePath.split("/").length - 1)}docs/glossary.md#${encodeURIComponent(id)}`,
        children: [{ type: "text", value: term }],
      });
      previous = match.index + term.length;
    }
    if (previous < value.length) children.push({ type: "text", value: value.slice(previous) });
    return children;
  };
  const walk = (parent: Parent) => {
    parent.children = parent.children.flatMap(node => {
      if (node.type === "text") return linkText(node.value);
      if ("children" in node && node.type !== "heading" && node.type !== "link" && node.type !== "linkReference") walk(node);
      return [node];
    });
  };
  walk(tree);
}
