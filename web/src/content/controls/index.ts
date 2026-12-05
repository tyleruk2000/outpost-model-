/**
 * The controls registry: one explanation per control id, gathered from one file per
 * feature so that work on different screens does not touch the same file.
 *
 * To add a feature's file: create `controls/<feature>.ts` exporting
 * `<feature>Controls` (and `<feature>Drafts` if it keeps any), and spread it below.
 * See `README.md` in this folder.
 */

import { trainControls, trainDrafts } from "./train";
import type { ControlExplanation, DraftExplanation } from "./types";

export const controls = {
  ...trainControls,
} as const satisfies Record<string, ControlExplanation>;

/** A registered, fully explained control id. */
export type ControlId = keyof typeof controls;

/** Text kept for controls still on the pending list; see `DraftExplanation`. */
export const drafts: Readonly<Record<string, DraftExplanation>> = {
  ...trainDrafts,
};

export type Explanation = ControlExplanation | DraftExplanation;

/** The explanation for an id, full or draft, or undefined when there is none. */
export function explanationFor(id: string): Explanation | undefined {
  return (controls as Record<string, ControlExplanation>)[id] ?? drafts[id];
}

export { trainControlId } from "./train";
export type * from "./types";
