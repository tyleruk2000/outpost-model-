/**
 * The one check that a page has no sideways scroll, shared by every spec.
 *
 * The specs used to check this five ways: the document element alone or with the body,
 * read once or polled, and with `toBe(width)` or `toBeLessThanOrEqual(width)`. They are
 * not equivalent: the body can be wider than the document element's scroll width reports,
 * a single read can catch a page before its last data has drawn, and a check against
 * 390 px means nothing when the viewport is not 390 px wide. This one is the strictest of
 * them that is still correct:
 *
 * - the viewport must be `width` wide, so the check is made at the width it names;
 * - the wider of the body's and the document element's scroll widths must not pass
 *   `width`;
 * - it is polled (the suite's expect timeout), so a page still drawing is waited for, and
 *   when it fails it names the elements that reach past the right edge.
 */

import { expect, type Page } from "@playwright/test";
import { overflow } from "../widen-text";

/** The wider of the body's and the document element's scroll widths, in CSS pixels. */
export function pageScrollWidth(page: Page): Promise<number> {
  return page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth));
}

/** Fails unless the page, at a viewport `width` px wide, has no horizontal overflow. */
export async function noPageOverflow(page: Page, width: number, label?: string): Promise<void> {
  const where = label ? `${label}: ` : "";
  expect(page.viewportSize()?.width, `${where}the viewport is ${width} px wide`).toBe(width);
  try {
    await expect.poll(() => pageScrollWidth(page), { message: `${where}no page scroll at ${width} px` })
      .toBeLessThanOrEqual(width);
  } catch (error) {
    const wide = await overflow(page, width).catch(() => null);
    if (wide && error instanceof Error) error.message = `${error.message}\n\nReaching past the edge: ${wide}`;
    throw error;
  }
}
