import { Fragment, useLayoutEffect, useMemo, useRef } from "react";
import "./CodeExcerpt.css";

type Colour = "comment" | "string" | "keyword" | "number" | "name";
type Piece = { text: string; colour?: Colour };
type Dialect = "python" | "shell" | "json" | "typescript" | "config";

const languages: Record<string, Dialect> = {
  python: "python", py: "python", sh: "shell", shell: "shell", bash: "shell",
  json: "json", jsonc: "typescript", ts: "typescript", js: "typescript",
  yaml: "config", yml: "config", toml: "config",
};
const keywords: Record<Dialect, Set<string>> = {
  python: new Set("and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield".split(" ")),
  shell: new Set("if then elif else fi for in do done case esac while function export cd curl python python3 uv pnpm git brew docker".split(" ")),
  json: new Set(["true", "false", "null"]),
  typescript: new Set("as async await boolean break class const continue else export false for from function if import in interface let new null number of return string true type undefined while".split(" ")),
  config: new Set(["true", "false", "null"]),
};

/** Find the end of one literal in the original source, including line breaks.
 * Escapes only affect the search for the closing delimiter. Source is never decoded. */
function stringEnd(source: string, start: number, delimiter: string, dialect: Dialect) {
  const multiline = delimiter.length === 3 || dialect === "shell" || delimiter === "`";
  let i = start + delimiter.length;
  while (i < source.length) {
    if (source.startsWith(delimiter, i)) return i + delimiter.length;
    if (!multiline && source[i] === "\n") break;
    if (source[i] === "\\" && !(dialect === "shell" && delimiter === "'")) {
      i += source.startsWith("\\\r\n", i) ? 3 : 2;
    } else {
      i++;
    }
  }
  return Math.min(i, source.length);
}

function scan(source: string, language: string) {
  const key = language.toLowerCase();
  if (!Object.hasOwn(languages, key)) return [{ text: source }];
  const dialect = languages[key]!;
  // Match starts only. A string or comment advances the scanner to its end, so
  // a hash inside a docstring cannot turn into a comment on the following line.
  const starts = /["'`#]|\/\/|\/\*|\$[a-zA-Z_]\w*|--?[a-zA-Z][\w-]*|[a-zA-Z_]\w*|\b(?:0[xX][\da-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d[\d_]*)?)/g;
  const result: Piece[] = [];
  let plain = 0;
  let match;
  while ((match = starts.exec(source))) {
    const [word] = match;
    const start = match.index;
    let end = starts.lastIndex;
    let colour: Colour | undefined;
    const hashComment = word === "#" && (dialect === "python" || dialect === "config" ||
      (dialect === "shell" && (start === 0 || /[\s;|&()]/.test(source[start - 1]!))));
    if (hashComment || (word === "//" && dialect === "typescript")) {
      const newline = source.indexOf("\n", end);
      end = newline < 0 ? source.length : newline;
      colour = "comment";
    } else if (word === "/*" && dialect === "typescript") {
      const close = source.indexOf("*/", end);
      end = close < 0 ? source.length : close + 2;
      colour = "comment";
    } else if (word === '"' || (word === "'" && dialect !== "json") || (word === "`" && dialect === "typescript")) {
      const triple = (dialect === "python" || dialect === "config") && source.startsWith(word.repeat(3), start);
      end = stringEnd(source, start, triple ? word.repeat(3) : word, dialect);
      colour = "string";
    } else if (keywords[dialect].has(word)) colour = "keyword";
    else if (/^\d/.test(word)) colour = "number";
    else if (dialect === "shell" && /^[-$]/.test(word)) colour = "name";
    else if (dialect === "python" && /^[a-zA-Z_]/.test(word) && source[end] === "(") colour = "name";

    if (colour) {
      if (start > plain) result.push({ text: source.slice(plain, start) });
      result.push({ text: source.slice(start, end), colour });
      starts.lastIndex = plain = end;
    }
  }
  if (plain < source.length) result.push({ text: source.slice(plain) });
  return result;
}

function paint(pieces: Piece[]) {
  return pieces.map(({ text, colour }, index) => colour
    ? <span key={index} className={`source-${colour}`}>{text}</span>
    : <Fragment key={index}>{text}</Fragment>);
}

export function SourceText({ source, language }: { source: string; language: string }) {
  return useMemo(() => paint(scan(source, language)), [source, language]);
}

export function sourceLineCount(source: string) {
  return source.replace(/\n$/, "").split("\n").length;
}

/** Lines retain their actual terminators, including a final newline. The gutter
 * lives outside the code element so selecting the source preserves its text. */
function sourceLines(source: string, language: string) {
  const lines: Piece[][] = [[]];
  for (const piece of scan(source, language)) {
    const parts = piece.text.split("\n");
    parts.forEach((text, i) => {
      if (i > 0) {
        lines.at(-1)!.push({ text: "\n" });
        lines.push([]);
      }
      if (text) lines.at(-1)!.push({ ...piece, text });
    });
  }
  if (source.endsWith("\n")) lines.pop();
  return lines;
}

interface SourceListingProps {
  source: string;
  language: string;
  start?: number;
  lineNumbers?: number[];
  selected?: number;
  selectedEnd?: number;
  /** The whole-file guide reader owns fragment navigation and document focus. */
  guideFile?: boolean;
  label?: string;
}

export function SourceListing({ source, language, start = 1, lineNumbers, selected, selectedEnd = selected, guideFile = false, label }: SourceListingProps) {
  const lines = useMemo(() => sourceLines(source, language), [source, language]);
  const pane = useRef<HTMLPreElement>(null);
  const firstRow = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const box = pane.current;
    const row = firstRow.current;
    if (!box || !row || guideFile) return;
    const rowBox = row.getBoundingClientRect();
    const paneBox = box.getBoundingClientRect();
    box.scrollTop += rowBox.top - paneBox.top + (rowBox.height - paneBox.height) / 2;
  }, [source, start, lineNumbers, selected, guideFile]);
  const numberAt = (index: number) => lineNumbers?.[index] ?? start + index;
  const marked = (number: number) => selected !== undefined && selectedEnd !== undefined && number >= selected && number <= selectedEnd;
  return <pre ref={pane} tabIndex={0} className={guideFile ? "guide-source__code source-listing" : "code-excerpt__body source-listing"}
    role={label ? "region" : undefined} aria-label={label}>
    <span className="source-listing__gutter" aria-hidden="true">
      {lines.map((_, index) => {
        const number = numberAt(index);
        return <span key={number} className="code-excerpt__row" aria-current={number === selected || undefined}
          data-selected={marked(number) || undefined}>{number}</span>;
      })}
    </span>
    <code>
      {lines.map((pieces, i) => {
        const number = numberAt(i);
        return <span key={number} className="code-excerpt__row code-excerpt__text" ref={number === selected ? firstRow : undefined}
          id={guideFile ? `L${number}` : undefined} tabIndex={guideFile ? -1 : undefined}
          aria-current={number === selected || undefined} data-selected={marked(number) || undefined}>{paint(pieces)}</span>;
      })}
    </code>
  </pre>;
}
