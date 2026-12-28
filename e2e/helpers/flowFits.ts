/**
 * Every check of a process flow's state that the flow diagrams design names
 * (docs/superpowers/specs/2026-12-28-flow-diagrams-design.md, "Wide screens and 390 px"):
 * no page scroll at 390 px in both themes, with wider text, at twice the text size and both
 * together, and at 1440 px. Shared by the specs of every screen that draws one.
 */
import type { Page } from "@playwright/test";
import { noPageOverflow } from "./layout";
import { WIDER } from "../widen-text";

export async function flowFits(page: Page, label: string) {
  for (const theme of ["light", "dark"] as const) {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
    await noPageOverflow(page, 390, `${label}, ${theme}`);
  }
  for (const [name, css] of [["wider text", WIDER], ["twice the text size", "html { font-size: 200% !important; }"],
    ["wider text at twice the size", `${WIDER}\nhtml { font-size: 200% !important; }`]] as const) {
    const tag = await page.addStyleTag({ content: css });
    await noPageOverflow(page, 390, `${label}, ${name}`);
    await tag.evaluate(node => node.remove());
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await noPageOverflow(page, 1440, `${label} at 1440 px`);
}
