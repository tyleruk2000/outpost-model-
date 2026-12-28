/**
 * Wider text for the no-page-scroll checks. The lab uses the system's own typeface, so
 * the same screen is measured with a different font on every machine: GitHub's Linux
 * runner draws it in DejaVu Sans, which is wider than a Mac's San Francisco. Widening
 * the local font by letter spacing alone was not enough: the runner, widened the same
 * way, still came out wider, and found an overflow the Mac had passed.
 *
 * So the checks draw every piece of text in one monospaced font, Courier New (Liberation
 * Mono on Linux is built to its exact metrics), scaled with `font-size-adjust` so that
 * its "0" is 0.66 em wide, with 0.04 em letter spacing: 0.7 em a character. Measured on
 * the label "Unique parameters" at 12 px, DejaVu Sans is 0.57 em a character, the old
 * widened runner 0.65 em and San Francisco 0.53 em, so this is about 1.23 times the
 * runner's font and 1.08 times what the runner measured before.
 *
 * The scaling is for widths given in `ch`, which is the width of the font's "0" and leaves
 * letter spacing out. DejaVu Sans's "0" is 0.636 em; Courier New's alone is 0.6 em, so
 * with the font unscaled (0.6 em and 0.1 em spacing, until 28 December) a column sized in
 * `ch` came out narrower here than on the runner, and a list 399 px wide there passed at
 * 390 px here. Scaled, `ch` is 0.66 em, about 1.04 times DejaVu Sans's. The scaling needs
 * no font file and no font of a given name: any monospaced font the machine falls back to
 * is scaled to the same "0", and so to the same 0.7 em a character. A screen that fits
 * with it here fits on the runner, and both machines see the same widths.
 */

import type { Page } from "@playwright/test";

/** How wide this mode's text is, in em of its font size: a character, and the "0" that `ch` measures. */
export const WIDER_ADVANCE = 0.7;
export const WIDER_ZERO = 0.66;

export const WIDER = `*, *::before, *::after {
  font-family: "Courier New", "Liberation Mono", "Cousine", monospace !important;
  font-size-adjust: ch-width ${WIDER_ZERO} !important;
  letter-spacing: ${(WIDER_ADVANCE - WIDER_ZERO).toFixed(2)}em !important;
}`;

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
