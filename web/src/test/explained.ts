/**
 * The render-time half of the controls drift test (`content/controls/controls.test.ts`
 * is the static half). Every screen's test calls `expectEveryControlExplained` on what
 * it has drawn, so a control linked to the registry whose help is never shown fails.
 *
 * For every element with `data-explain` or `data-action` it checks:
 * - its `aria-describedby` names an element inside `[data-help-for="<the same id>"]`,
 *   the `ControlHelp` for that id, so the short line is both shown and read;
 * - for a setting, its accessible name is the entry's `label`, or one of its `choices`
 *   (a button per choice, as the Train presets are); or, for one of several alike
 *   controls (a checkbox per row), the label followed by what tells it apart: its
 *   `aria-labelledby` names first an element whose text is exactly the label, then at
 *   least one more (the row's header), so a screen reader hears "Include notes/a.md",
 *   not "Include" again and again.
 */

import { expect } from "vitest";
import { explanationFor } from "../content/controls";

const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export function expectEveryControlExplained(container: HTMLElement = document.body): void {
  const controls = [...container.querySelectorAll<HTMLElement>("[data-explain], [data-action]")];
  expect(controls.length, "no control linked to the registry was drawn").toBeGreaterThan(0);
  const unexplained: string[] = [];
  for (const control of controls) {
    const id = control.getAttribute("data-action") ?? control.getAttribute("data-explain")!;
    const shown = (control.getAttribute("aria-describedby") ?? "").split(/\s+/).filter(Boolean)
      .some(ref => control.ownerDocument.getElementById(ref)?.closest(`[data-help-for="${id}"]`));
    if (!shown) unexplained.push(`${id} (${control.tagName.toLowerCase()} "${control.textContent?.trim().slice(0, 40) ?? ""}")`);
    const entry = explanationFor(id);
    if (entry?.kind === "setting") {
      const names = [entry.label, ...(entry.choices ?? []).map(([label]) => label)];
      const parts = (control.getAttribute("aria-labelledby") ?? "").split(/\s+/).filter(Boolean)
        .map(ref => control.ownerDocument.getElementById(ref)?.textContent?.replace(/\s+/g, " ").trim() ?? "");
      const qualified = parts.length > 1 && names.includes(parts[0]!) && parts.slice(1).every(Boolean);
      expect(control, `${id}: named as the entry's label or one of its choices${qualified ? ", followed by what tells it apart" : ""}`)
        .toHaveAccessibleName(qualified
          ? new RegExp(`^${escapeRegExp(parts[0]!)} \\S`)
          : new RegExp(`^(${names.map(escapeRegExp).join("|")})$`));
    }
  }
  // Render <ControlHelp id="…"> for each, and name its short line in aria-describedby.
  expect(unexplained, "controls whose help is not drawn or not linked").toEqual([]);
}
