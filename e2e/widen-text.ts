/**
 * Wider text for the no-page-scroll checks. The lab uses the system's own typeface, so
 * the same screen is measured with a different font on every machine (Linux's DejaVu
 * Sans is wider than a Mac's San Francisco or Inter). Letter spacing widens all text,
 * whatever the font, so a screen that fits with it fits with any likely system font.
 */

import type { Page } from "@playwright/test";

// About as much wider as DejaVu Sans is than Inter, on top of whatever font is here.
export const WIDER = "*, *::before, *::after { letter-spacing: 0.08em !important; }";

/** Widens text on every page this tab opens from now on, including after `goto`. */
export async function widenText(page: Page) {
  await page.addInitScript(css => {
    const add = () => {
      if (document.getElementById("e2e-wider-text")) return;
      const style = document.createElement("style");
      style.id = "e2e-wider-text";
      style.textContent = css;
      document.head.append(style);
    };
    if (document.head) add();
    else document.addEventListener("DOMContentLoaded", add, { once: true });
  }, WIDER);
}

/**
 * The page's scroll width, or, when it is wider than `width`, the page width and the
 * innermost elements that reach past the right edge outside any scrolling box, so a
 * failure names what to fix.
 */
export async function overflow(page: Page, width: number): Promise<string | null> {
  return page.evaluate(limit => {
    const scroll = Math.max(document.body.scrollWidth, document.documentElement.scrollWidth);
    if (scroll <= limit) return null;
    // Inside a box that scrolls or clips and itself fits, an element cannot widen the page.
    const clipped = (element: Element | Text) => {
      for (let at = element.parentElement; at && at !== document.body; at = at.parentElement) {
        if (getComputedStyle(at).overflowX !== "visible" && at.getBoundingClientRect().right <= limit + 0.5) return true;
      }
      return false;
    };
    const describe = (element: Element) => {
      const parts: string[] = [];
      for (let at: Element | null = element; at && at !== document.body && parts.length < 5; at = at.parentElement) {
        const classes = typeof at.className === "string" && at.className ? "." + at.className.trim().split(/\s+/).join(".") : "";
        parts.unshift(at.tagName.toLowerCase() + classes);
      }
      const box = element.getBoundingClientRect();
      return `${parts.join(" > ")} [${Math.round(box.left)}..${Math.round(box.right)}]`;
    };
    const wide = [...document.body.querySelectorAll("*")].filter(element => {
      const box = element.getBoundingClientRect();
      return box.width > 0 && box.right > limit + 0.5 && !clipped(element);
    });
    const leaves = wide.filter(element => !wide.some(other => other !== element && element.contains(other)));
    // Text can also run out of a box that itself fits.
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const spilling: string[] = [];
    for (let node = walker.nextNode(); node && spilling.length < 4; node = walker.nextNode()) {
      const parent = node.parentElement;
      if (!parent || !node.textContent?.trim() || clipped(node as Text)) continue;
      const range = document.createRange();
      range.selectNodeContents(node);
      const box = range.getBoundingClientRect();
      if (box.width > 0 && box.right > limit + 0.5) spilling.push(`text "${node.textContent.trim().slice(0, 40)}" in ${describe(parent)}`);
    }
    return `${scroll} px: ${[...leaves.slice(0, 4).map(describe), ...spilling].join("; ")}`;
  }, width);
}
