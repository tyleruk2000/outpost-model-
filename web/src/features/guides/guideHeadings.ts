import GitHubSlugger from "github-slugger";
import type { Root, RootContent } from "mdast";
import remarkGfm from "remark-gfm";
import remarkParse from "remark-parse";
import { unified } from "unified";

const parser = unified().use(remarkParse).use(remarkGfm).freeze();

export function parseGuide(text: string): Root {
  return parser.parse(text);
}

export interface GuideHeading {
  id: string;
  title: string;
  level: number;
  line: number;
}

function headingText(node: RootContent): string {
  if ("children" in node) return node.children.map(headingText).join("");
  if (node.type === "text" || node.type === "inlineCode") return node.value;
  if (node.type === "image" || node.type === "imageReference") return node.alt ?? "";
  return "";
}

/** One GitHub-style sequence per document, shared by headings, links and the contents. */
export function collectGuideHeadings(tree: Root, addIds = false): GuideHeading[] {
  const slugs = new GitHubSlugger();
  const headings: GuideHeading[] = [];
  const walk = (node: Root | RootContent) => {
    if (node.type === "heading") {
      const title = headingText(node);
      const id = slugs.slug(title);
      headings.push({ id, title, level: node.depth, line: node.position?.start.line ?? 1 });
      if (addIds) {
        node.data ??= {};
        node.data.hProperties = { id };
      }
    }
    if ("children" in node) node.children.forEach(walk);
  };
  walk(tree);
  return headings;
}

export function guideHeadings(text: string): GuideHeading[] {
  return collectGuideHeadings(parseGuide(text));
}
