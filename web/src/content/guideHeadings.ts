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

// A line that is an ATX heading wherever it stands outside code and HTML blocks.
const HEADING_LINE = /^ {0,3}#{1,6}(?:[ \t]|$)/;
// Structure a line-by-line reading would misread: a fence, an HTML block or a reference or
// footnote definition (at the start of a line or behind quote and list markers), a setext
// underline (or "-" break), or a "#" behind a quote or list marker.
const OTHER_STRUCTURE = /^[ \t>*+\-\d.)]*(?:```|~~~|<|\[[^\]]*\]:)|^ {0,3}(?:=+[ \t]*$|-+[ \t]*$)|^(?! {0,3}#{1,6}(?:[ \t]|$))[ \t>*+\-\d.)]*#/m;

/**
 * Whether outlineHeadings can read this document from its heading lines alone. A carriage
 * return is left to the full parse: a line of "#" alone ended by "\r\n" is an empty heading
 * there, but not to the line test.
 */
export function headingLinesSuffice(text: string): boolean {
  return !text.includes("\r") && !OTHER_STRUCTURE.test(text);
}

/**
 * The same headings as guideHeadings, with the same ids and lines, for a document of plain
 * headings and prose such as the glossary. Parsing the whole 165 KB glossary took about
 * 0.2 s on a fast machine and held the page still while the first glossary link was drawn;
 * parsing its heading lines alone, each on its own line, takes about a tenth of that. A
 * document with other structure is parsed in full.
 */
export function outlineHeadings(text: string): GuideHeading[] {
  if (!headingLinesSuffice(text)) return guideHeadings(text);
  return guideHeadings(text.split("\n").map(line => HEADING_LINE.test(line) ? line : "").join("\n"));
}

// The first line that could end a level-one heading: an ATX "# " line or a setext "===" underline.
const LEVEL_ONE_LINE = /^ {0,3}(?:#(?:[ \t]|$)|=+[ \t]*$)/m;

/**
 * The document's first level-one heading, as guideHeadings would report it. The contents
 * list needs the title of every guide; parsing every guide in full to find it took about
 * two seconds for 2 MB of Markdown. Block structure is read from the top down, so the text
 * up to the first line that could end a level-one heading gives the same first heading.
 * When that line is not one (for example a "#" comment in a code block), parse it all.
 */
export function guideTitle(text: string): string | undefined {
  const candidate = LEVEL_ONE_LINE.exec(text);
  if (!candidate) return guideHeadings(text).find(heading => heading.level === 1)?.title;
  const end = text.indexOf("\n", candidate.index);
  const prefix = guideHeadings(end < 0 ? text : text.slice(0, end)).find(heading => heading.level === 1);
  return prefix ? prefix.title : guideHeadings(text).find(heading => heading.level === 1)?.title;
}
