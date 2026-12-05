/**
 * The controls registry: one explanation per control id, gathered from one file per
 * feature (`train.ts`, …) so that work on different screens never edits the same file.
 *
 * Every `*.ts` file here except this one and `types.ts` is read: its exports whose
 * names end in `Controls` are entries, and those ending in `Drafts` are drafts. A new
 * feature only adds its own file. The drift test loads each file on its own instead,
 * so that one feature's unfinished file does not hide the others' results. See
 * `README.md` in this folder.
 */

import type { ControlExplanation, DraftExplanation } from "./types";

const modules = import.meta.glob<Record<string, unknown>>(["./*.ts", "!./index.ts", "!./types.ts", "!./*.test.ts"], { eager: true });

function gather<T>(suffix: string): Record<string, T> {
  const out: Record<string, T> = {};
  for (const [file, exports] of Object.entries(modules).sort(([a], [b]) => a.localeCompare(b))) {
    for (const [name, value] of Object.entries(exports)) {
      if (!name.endsWith(suffix) || typeof value !== "object" || value === null) continue;
      for (const [id, entry] of Object.entries(value as Record<string, T>)) {
        if (id in out) throw new Error(`The control id ${id} is registered twice (again in ${file}).`);
        out[id] = entry;
      }
    }
  }
  return out;
}

/** Every fully explained control, by id. */
export const controls: Readonly<Record<string, ControlExplanation>> = gather<ControlExplanation>("Controls");

/** Text kept for controls still on the pending list; see `DraftExplanation`. */
export const drafts: Readonly<Record<string, DraftExplanation>> = gather<DraftExplanation>("Drafts");

export type Explanation = ControlExplanation | DraftExplanation;

/** The explanation for an id, full or draft, or undefined when there is none. */
export function explanationFor(id: string): Explanation | undefined {
  return controls[id] ?? drafts[id];
}

export { trainControlId } from "./train";
export type * from "./types";
