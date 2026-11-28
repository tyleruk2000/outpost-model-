/**
 * Renders the small Markdown the teaching text is written in: paragraphs separated by
 * blank lines, `-` and `1.` lists, `code`, **bold** and *emphasis*.
 *
 * Built from React elements, never from HTML strings, so text can contain `<` and
 * `&` freely and nothing in it can run.
 */

import type { ReactNode } from "react";

// `code` first, so markup inside code is shown as written.
const INLINE = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\*[^*]+\*)/g;

function inline(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    const index = match.index;
    if (index > last) parts.push(text.slice(last, index));
    const [whole, code, bold] = match;
    const key = `${index}`;
    if (code) parts.push(<code key={key}>{whole.slice(1, -1)}</code>);
    else if (bold) parts.push(<strong key={key}>{whole.slice(2, -2)}</strong>);
    else parts.push(<em key={key}>{whole.slice(1, -1)}</em>);
    last = index + whole.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

type Block = { kind: "p"; text: string } | { kind: "ul" | "ol"; items: string[] };

const BULLET = /^- /;
const NUMBER = /^\d+\. /;

/** Split the text into paragraphs and lists. Consecutive list items join one list. */
function blocks(text: string): Block[] {
  const found: Block[] = [];
  for (const chunk of text.split(/\n\s*\n/)) {
    const lines = chunk.split("\n").map((line) => line.trim()).filter(Boolean);
    if (lines.length === 0) continue;
    const kind = lines.every((line) => BULLET.test(line)) ? "ul" : lines.every((line) => NUMBER.test(line)) ? "ol" : "p";
    if (kind === "p") {
      found.push({ kind, text: lines.join(" ") });
      continue;
    }
    const items = lines.map((line) => line.replace(kind === "ul" ? BULLET : NUMBER, ""));
    const previous = found.at(-1);
    if (previous && previous.kind === kind) previous.items.push(...items);
    else found.push({ kind, items });
  }
  return found;
}

export function Markdown({ text }: { text: string }) {
  return (
    <>
      {blocks(text).map((block, index) => {
        if (block.kind === "p") return <p key={index}>{inline(block.text)}</p>;
        const List = block.kind;
        return (
          <List key={index}>
            {block.items.map((item, itemIndex) => (
              <li key={itemIndex}>{inline(item)}</li>
            ))}
          </List>
        );
      })}
    </>
  );
}
