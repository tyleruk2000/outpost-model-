/**
 * The Train form's logic, apart from how it looks: reading what was typed into each
 * field, checking it against the field's limits the way the server will
 * (`kinds/gpt_kind.py` `_check_field` and `validate`), building the run's settings,
 * and finding which field a refusal is about.
 */

import { ApiError } from "../../api/client";
import type { Preset, RunConfig, SettingField } from "../../api/types";

/** What is typed in each field, by field name: always text, so a half-typed number stays as typed. */
export type FormValues = Record<string, string>;

/** The stable fragment and control id for a field on the Train page. */
export function trainFieldId(name: string): string {
  return `train-field-${name}`;
}

export type Parsed = { ok: true; value: number | string | boolean } | { ok: false; problem: string };

const WHOLE = /^[+-]?\d+$/;

/**
 * The field types the form has a control for. A field of any other type (a kind can
 * add one before the form learns it) is not shown and is left out of the settings
 * sent, so the server uses its default.
 */
const EDITABLE_TYPES: ReadonlySet<string> = new Set(["int", "float", "text", "choice", "switch"]);

export function isEditable(field: SettingField): boolean {
  return EDITABLE_TYPES.has(field.type);
}

/** A field's starting text: its default, written as the form shows numbers. */
export function initialValue(field: SettingField): string {
  if (field.default === null || field.default === undefined) return "";
  return String(field.default);
}

/** Read one field's text as the value the server wants, or say what is wrong with it. */
export function parseField(field: SettingField, raw: string): Parsed {
  // A switch's value is held as "true" or "false", as the address carries it too.
  if (field.type === "switch") {
    if (raw === "true" || raw === "false") return { ok: true, value: raw === "true" };
    return { ok: false, problem: "On or off, please." };
  }
  if (field.type === "text" || field.type === "choice") {
    if (raw === "") return { ok: false, problem: "This cannot be empty." };
    if (field.type === "choice" && field.choices && !field.choices.includes(raw)) {
      return { ok: false, problem: `One of ${field.choices.join(", ")}, please.` };
    }
    return { ok: true, value: raw };
  }
  const text = raw.trim();
  if (field.type === "int" && !WHOLE.test(text)) return { ok: false, problem: "A whole number, please." };
  const value = Number(text);
  if (text === "" || !Number.isFinite(value)) return { ok: false, problem: "A number, please." };
  if (field.min !== null && value < field.min) return { ok: false, problem: `At least ${field.min}.` };
  if (field.max !== null && value > field.max) return { ok: false, problem: `At most ${field.max}.` };
  return { ok: true, value };
}

/**
 * What is wrong with each field, by name; fields that are fine are left out. Besides
 * each field's own limits, the width must divide evenly between the attention heads.
 */
export function formProblems(fields: SettingField[], values: FormValues): Record<string, string> {
  const problems: Record<string, string> = {};
  const parsed: Record<string, number | string | boolean> = {};
  for (const field of fields) {
    if (!isEditable(field)) continue;
    const result = parseField(field, values[field.name] ?? "");
    if (result.ok) parsed[field.name] = result.value;
    else problems[field.name] = result.problem;
  }
  const width = parsed.n_embd;
  const heads = parsed.n_head;
  if (typeof width === "number" && typeof heads === "number" && heads > 0 && width % heads !== 0) {
    problems.n_head = `The width, ${width}, does not divide evenly between ${heads} heads.`;
  }
  return problems;
}

/** The run's settings to send, every field read as its type. Call only when there are no problems. */
export function buildConfig(fields: SettingField[], values: FormValues): RunConfig {
  const config: RunConfig = {};
  for (const field of fields) {
    if (!isEditable(field)) continue;
    const result = parseField(field, values[field.name] ?? "");
    if (result.ok) config[field.name] = result.value;
  }
  return config;
}

/**
 * Whether a switch is on as the form shows it: on means "remove the part" for a
 * switch that `removes` one (the value sent is then false), and "true" otherwise.
 */
export function switchIsOn(field: SettingField, raw: string): boolean {
  return field.removes ? raw === "false" : raw === "true";
}

/** The text a switch's value is held as when it is turned `on` (see `switchIsOn`). */
export function switchValue(field: SettingField, on: boolean): string {
  return String(field.removes ? !on : on);
}

/**
 * The labels of the switches a run's settings have turned on ("No MLP"), in the
 * form's order. A switch the settings leave out keeps its part, as a run made before
 * switches existed does.
 */
export function switchesOn(fields: SettingField[], config: Record<string, unknown>): string[] {
  return fields
    .filter((field) => field.type === "switch" && field.removes)
    .filter((field) => {
      const value = config[field.name];
      return typeof value === "boolean" && switchIsOn(field, String(value));
    })
    .map((field) => field.label);
}

/** "About 20 across the run": a snapshot interval of a twentieth of the steps, rounded down, and at least 1. */
export function twentySnapshots(steps: number): number {
  return Math.max(1, Math.floor(steps / 20));
}

/** The preset whose every value the form holds now, if any. */
export function matchingPreset(presets: Record<string, Preset>, fields: SettingField[], values: FormValues): string | null {
  for (const [name, preset] of Object.entries(presets)) {
    const matches = Object.entries(preset).every(([key, value]) => {
      const field = fields.find((item) => item.name === key);
      if (!field) return false;
      const parsed = parseField(field, values[key] ?? "");
      return parsed.ok && parsed.value === value;
    });
    if (matches) return name;
  }
  return null;
}

/** The field a refusal belongs beside: the codes that are about one setting, and `bad_config`, which names it. */
const FIELD_OF_CODE: Record<string, string> = {
  dataset_too_small: "block_size",
  dataset_not_found: "dataset_id",
  tokeniser_not_found: "tokeniser_id",
  tokeniser_not_ready: "tokeniser_id",
  device_unavailable: "device",
};

export function refusalField(error: unknown, fields: SettingField[]): string | null {
  if (!(error instanceof ApiError)) return null;
  const names = new Set(fields.map((field) => field.name));
  const byCode = FIELD_OF_CODE[error.code];
  if (byCode) return names.has(byCode) ? byCode : null;
  if (error.code !== "bad_config") return null;
  // "n_layer must be at most 12, not 13.", "n_embd (60) must divide …", "The setting seed is missing."
  const named = /^The setting (\w+) is missing/.exec(error.message)?.[1] ?? /^(\w+)\b/.exec(error.message)?.[1];
  return named && names.has(named) ? named : null;
}
