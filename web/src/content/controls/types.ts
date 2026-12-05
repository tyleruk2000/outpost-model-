/**
 * The shape of an explanation in the controls registry. Every field the owner's rule
 * needs is required, so leaving one out is a type error; the drift test
 * (`controls.test.ts`) also fails on a field that is present but empty.
 *
 * See `README.md` in this folder for how to write an entry.
 */

/** One option of a control that is not a number, and what choosing it does. */
export type Choice = readonly [label: string, effect: string];

/** What more and less does (a number), or what each option does (anything else). */
type Effect =
  | { up: string; down: string; choices?: never }
  | { choices: readonly Choice[]; up?: never; down?: never };

/** The name used for the setting in papers, config files and interviews. */
type Term =
  /** Must be the heading, or a name in brackets after the heading, of an entry in `docs/glossary.md`. */
  | { term: string; noTermReason?: never }
  /** For a control with no industry name, such as a view filter: say why. */
  | { term: null; noTermReason: string };

/**
 * A measurement of the effect. Never an invented number.
 * - `recorded`: a measurement written down in the repository, with where it is and the
 *   machine and conditions it was taken on.
 * - `live`: the screen supplies the number at render time (`ControlHelp`'s `live`
 *   prop); the string says what the screen shows.
 * - `server`: the server's own field text holds the measurement; the screen passes
 *   the field and these parts of it are shown (`SettingRow` does this for Train).
 */
export type Measured =
  | { recorded: string; where: string }
  | { live: string }
  | { server: readonly ("help" | "too_low" | "too_high" | "look_for" | "why")[]; where: string };

type Measure =
  | { measured: Measured; notMeasured?: never }
  /** Say why nothing was measured (no experiment exists, or it is not something a number describes). */
  | { notMeasured: string; measured?: never };

interface SettingFields {
  kind: "setting";
  /** The control's accessible name, exactly. */
  label: string;
  /** The always-visible line: what it changes, naming the mechanism. */
  short: string;
  /** The default, as the person sees it. */
  defaultValue: string;
  /** Why that default, from the code or its comments; or say plainly that the code records no reason. */
  defaultWhy: string;
  /** The allowed values and what happens at the limits, or what is refused. */
  range: string;
  /** Where the value takes effect: `server/…` or `web/src/…` file and symbol. */
  source: string;
  /** Optional extra detail for the panel. */
  technical?: string;
}

export type SettingExplanation = SettingFields & Effect & Term & Measure;

/** A button that acts: starts work, saves, deletes, changes a setting or connects out. */
export interface ActionExplanation {
  kind: "action";
  /** The button's accessible name, exactly (the usual one when it changes). */
  label: string;
  /** The always-visible line: what happens when it is pressed. */
  does: string;
  /** Whether and how the result can be undone. */
  undo: string;
  /** false, or where it connects to outside this computer. */
  connectsOut: false | string;
  /** Where the action takes effect: file and symbol. */
  source: string;
}

export type ControlExplanation = SettingExplanation | ActionExplanation;

/**
 * Text kept from before the registry for a control that is still on the pending list
 * (`pending/<feature>.json`). It is shown by the same component, so nothing is lost while it
 * waits, but it does not count as explained. Replace it with a full entry, and remove
 * the control from the pending list, in one change.
 */
export interface DraftExplanation {
  kind: "draft";
  label: string;
  short: string;
  choices: readonly Choice[];
  technical?: string;
}
