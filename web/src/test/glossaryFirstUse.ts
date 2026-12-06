/**
 * Glossary at first use, checked on what a screen's test has drawn. For each word in
 * `FIRST_USE_TERMS` that appears in the screen's visible prose, its first appearance,
 * in reading order, must be one action from a definition:
 * - inside a link to its glossary entry (`GlossaryTerm`), or
 * - inside a control's label or its registered help (`[data-help-for]`), whose help
 *   button opens the entry's explanation and glossary link.
 *
 * Reading order is document order inside `<main>` (or the container). Text the reader
 * does not see yet (inside a closed `<details>`, `hidden`, or
 * `aria-hidden`) is skipped; so is text that cannot hold a link or is not prose:
 * headings, buttons, links to elsewhere, form options, code, pictures (`figure`) and
 * tables, whose labels and cells name things rather than explain them. A word defined
 * where it stands is marked `<dfn>`; a screen's name ("Datasets") is not the word.
 */
import { waitFor } from "@testing-library/react";
import { expect } from "vitest";
import { FIRST_USE_TERMS } from "../content/firstUseTerms";

const SKIP = "h1, h2, h3, h4, h5, h6, dt, summary, button, select, option, textarea, input, code, samp, kbd, pre, svg, figure, table, [aria-hidden='true'], [hidden], .visually-hidden";
// `.context-help-fact`: a fact whose name has its explanation behind a ? (`ContextHelp`).
const DEFINED = "a[href*='/guides/glossary'], dfn, [data-help-for], label, legend, .setting, .context-help-fact";
/** Screen names, which are not the word itself: "Datasets" is the screen. */
const SCREEN_NAMES = new Set(["Datasets", "Tokenisers", "Runs", "Explore", "Chat", "Train"]);

function hiddenByDetails(node: Element): boolean {
  for (let details = node.closest("details"); details; details = details.parentElement?.closest("details") ?? null) {
    if (details.open) continue;
    const summary = details.querySelector(":scope > summary");
    if (!summary?.contains(node)) return true;
  }
  return false;
}

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** The first-use words this screen shows without a definition one action away. */
export function undefinedAtFirstUse(container: Element = document.querySelector("main") ?? document.body): string[] {
  const walker = container.ownerDocument.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  const texts: Text[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) texts.push(node as Text);
  const missing: string[] = [];
  for (const { term, words } of FIRST_USE_TERMS) {
    const pattern = new RegExp(`(?<![\\p{L}\\p{N}_-])(?:${words.map(escape).join("|")})(?![\\p{L}\\p{N}_-])`, "iu");
    for (const text of texts) {
      const parent = text.parentElement;
      if (!parent) continue;
      const found = text.data.match(pattern);
      if (!found || SCREEN_NAMES.has(found[0])) continue;
      if (parent.closest(SKIP) || hiddenByDetails(parent)) continue;
      // A link to somewhere other than the glossary cannot hold a glossary link.
      const link = parent.closest("a");
      if (link && !link.matches(DEFINED)) continue;
      if (!parent.closest(DEFINED)) missing.push(`${term} ("${text.data.trim().slice(0, 70)}")`);
      break;
    }
  }
  return missing;
}

export function expectGlossaryAtFirstUse(container?: Element): void {
  expect(undefinedAtFirstUse(container), "words used before a definition is one action away").toEqual([]);
}

/** The same, waiting for `GlossaryTerm`, which links once the glossary has loaded. */
export async function expectGlossaryAtFirstUseSoon(container?: Element): Promise<void> {
  await waitFor(() => expectGlossaryAtFirstUse(container));
}
