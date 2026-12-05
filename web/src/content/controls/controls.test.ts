/**
 * The drift test for the controls registry (lab-3uy, `docs/settings-inventory.md`).
 *
 * It runs the inventory script over `web/src` and fails when:
 * - a control or acting button is neither linked to a registry entry nor on the
 *   pending list (a new control without an explanation);
 * - the pending list names a control that no longer needs it (now registered, or
 *   gone), so the list can only shrink;
 * - a registry entry has an empty field, a `term` with no glossary entry, a link of
 *   the wrong kind (a setting on a button that acts, or the other way round), or is
 *   used by no control;
 * - `registry.json`, the copy the server test reads, is out of date.
 *
 * Server-defined Train fields are linked by a computed id (`trainControlId`); the
 * server test `server/tests/test_controls_registry.py` checks those against every
 * model kind's fields.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";
import { glossaryAnchor } from "../../features/guides/guideGlossary";
import { controls, drafts } from "../controls";
import type { ControlExplanation } from "./types";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../../..");
const PENDING = path.join(here, "pending.json");
const REGISTRY = path.join(here, "registry.json");
const ANCHORS = path.join(here, "glossaryAnchors.json");

interface InventoryRecord {
  file: string; line: number; component: string; type: string; label: string;
  nav?: string | null; explain: string | null; action: string | null; exempt: string | null;
}

interface Pending {
  about: string;
  /** Controls not yet explained, by `recordKey`, with how many share that key. */
  controls: Record<string, number>;
  /** Server-defined Train fields not yet explained, by registry id (checked by the server test). */
  serverFields: string[];
}

// The same rules the script exports (`needsExplanation`, `recordKey`, `EXEMPT_REASONS`),
// repeated here so that this test does not import a script from outside `web/src`.
const NEVER_ACTS = new Set(["tab", "link role", "disclosure (aria-expanded)", "help disclosure", "navigate()"]);
const EXEMPT_REASONS = new Set(["navigation", "disclosure", "paging", "view", "selection"]);
const needsExplanation = (r: InventoryRecord) =>
  !r.type.startsWith("wrapper:") && r.type !== "input:hidden" && !(r.type === "button" && r.nav && NEVER_ACTS.has(r.nav));
const recordKey = (r: InventoryRecord) => `${r.file} :: ${r.component} :: ${r.type} :: ${r.label}`;

/**
 * Computed ids, allowed only where something else checks every value they can take.
 * Each entry: the expression's start, and the families of ids it produces.
 */
const DYNAMIC: { expression: RegExp; families: RegExp; checkedBy: string }[] = [
  { expression: /^\{trainControlId\("(gpt|embedding|minilm)", field\.name\)\}$/, families: /^train\.(gpt|embedding|minilm)\./,
    checkedBy: "server/tests/test_controls_registry.py (every field of every model kind)" },
];

function inventory(): InventoryRecord[] {
  const out = execFileSync(process.execPath, [path.join(root, "scripts/settings_inventory.mjs"), "--json"], {
    cwd: root, encoding: "utf8", maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(out) as InventoryRecord[];
}

/** Every name a glossary entry goes by, as `server/tests/test_docs.py` `_glossary_names` reads them. */
function glossaryNames(): Set<string> {
  const text = fs.readFileSync(path.join(root, "docs/glossary.md"), "utf8");
  const names = new Set<string>();
  for (const [, raw] of text.matchAll(/^### (.+)$/gm)) {
    const heading = raw!.replaceAll("`", "");
    const cut = heading.indexOf(" (");
    const main = cut === -1 ? heading : heading.slice(0, cut);
    const rest = cut === -1 ? "" : heading.slice(cut + 2);
    names.add(main.trim().toLowerCase());
    for (const alias of rest.replace(/\)$/, "").split(",")) if (alias.trim()) names.add(alias.trim().toLowerCase());
  }
  return names;
}

const records = inventory();
const registry: Readonly<Record<string, ControlExplanation>> = controls;
const pending = JSON.parse(fs.readFileSync(PENDING, "utf8")) as Pending;

/** Every string in an entry, with where it is, so an empty one can be named. */
function strings(value: unknown, at: string): [string, string][] {
  if (typeof value === "string") return [[at, value]];
  if (Array.isArray(value)) return value.flatMap((item, index) => strings(item, `${at}[${index}]`));
  if (value && typeof value === "object") return Object.entries(value).flatMap(([key, item]) => strings(item, `${at}.${key}`));
  return [];
}

/** What the test finds: which records are linked, to what, and which still wait. */
function classify() {
  const problems: string[] = [];
  const used = new Set<string>();
  const waiting = new Map<string, number>();
  const wait = (record: InventoryRecord) => waiting.set(recordKey(record), (waiting.get(recordKey(record)) ?? 0) + 1);
  for (const record of records) {
    // A wrapper use can name its entry (`explain="…"`), which counts as using it.
    if (record.type.startsWith("wrapper:") && record.explain && !record.explain.startsWith("{")) used.add(record.explain);
    if (!needsExplanation(record)) continue;
    const where = `${record.file}:${record.line} (${record.label})`;
    if (record.exempt) {
      if (record.type !== "button") problems.push(`${where}: only a button may say data-no-explain; a control needs an entry`);
      else if (!EXEMPT_REASONS.has(record.exempt)) problems.push(`${where}: data-no-explain="${record.exempt}" is not one of ${[...EXEMPT_REASONS].join(", ")}`);
      continue;
    }
    const link = record.action ?? record.explain;
    if (!link) { wait(record); continue; }
    if (link.startsWith("{")) {
      if (!DYNAMIC.some(rule => rule.expression.test(link))) problems.push(`${where}: the computed id ${link} is not one the tests can check; use a literal id or add a rule to DYNAMIC`);
      continue;
    }
    const entry = registry[link];
    if (entry) {
      used.add(link);
      if (record.action && entry.kind !== "action") problems.push(`${where}: data-action="${link}" names a setting entry`);
      if (record.explain && !record.action && entry.kind !== "setting") problems.push(`${where}: data-explain="${link}" names an action entry`);
    } else if (drafts[link]) {
      used.add(link);
      wait(record);
    } else problems.push(`${where}: "${link}" is not in the registry`);
  }
  return { problems, used, waiting };
}

const { problems, used, waiting } = classify();
const families = (id: string) => DYNAMIC.some(rule => rule.families.test(id));

it("links every control and acting button to the registry, or lists it as pending", () => {
  const unlisted: string[] = [];
  const stale: string[] = [];
  for (const [key, count] of waiting) {
    const listed = pending.controls[key] ?? 0;
    if (count > listed) unlisted.push(`${key} (${count - listed} not explained)`);
  }
  for (const [key, listed] of Object.entries(pending.controls)) {
    const count = waiting.get(key) ?? 0;
    if (listed > count) stale.push(`${key} (${listed - count} no longer pending: remove from pending.json)`);
  }
  const remaining = [...waiting.values()].reduce((sum, count) => sum + count, 0);
  // Printed directly: Vitest keeps console output of passing tests to itself.
  process.stdout.write(`Controls registry: ${Object.keys(registry).length} entries; ${remaining} controls and buttons still pending, and ${pending.serverFields.length} server fields.\n`);
  expect(problems).toEqual([]);
  // A control here is new or changed: add a registry entry and link it (see README.md).
  expect(unlisted).toEqual([]);
  // The pending list only shrinks: delete these keys (or lower their counts).
  expect(stale).toEqual([]);
});

it("fills every field of every entry, with a real-world term from the glossary", () => {
  const glossary = glossaryNames();
  const empty: string[] = [];
  const terms: string[] = [];
  for (const [id, entry] of Object.entries({ ...registry, ...drafts })) {
    for (const [at, text] of strings(entry, id)) if (text.trim() === "") empty.push(at);
    if ("term" in entry && typeof entry.term === "string" && !glossary.has(entry.term.toLowerCase())) terms.push(`${id}: ${entry.term}`);
  }
  expect(empty).toEqual([]);
  // Add an entry (or a name in brackets after a heading) to docs/glossary.md.
  expect(terms).toEqual([]);
});

it("uses every entry and every draft", () => {
  const unused = [...Object.keys(registry), ...Object.keys(drafts)].filter(id => !used.has(id) && !families(id));
  expect(unused).toEqual([]);
  const twice = Object.keys(drafts).filter(id => id in registry);
  expect(twice).toEqual([]);
});

/** Write `file` from the registry when asked, else check it matches. */
function generated(file: string, value: unknown) {
  const current = `${JSON.stringify(value, null, 1)}\n`;
  if (process.env.UPDATE_CONTROLS_REGISTRY === "1") fs.writeFileSync(file, current);
  // Regenerate with: UPDATE_CONTROLS_REGISTRY=1 pnpm vitest run src/content/controls
  expect(fs.existsSync(file) ? fs.readFileSync(file, "utf8") : "", path.basename(file)).toBe(current);
}

it("keeps registry.json, the copy the server test reads, up to date", () => {
  generated(REGISTRY, { controls: registry, drafts: Object.keys(drafts).sort() });
});

it("keeps glossaryAnchors.json, the glossary link for each term, up to date", () => {
  const terms = [...new Set(Object.values(registry).flatMap(entry => "term" in entry && entry.term ? [entry.term] : []))].sort();
  const anchors = Object.fromEntries(terms.map(term => [term, glossaryAnchor(term) ?? ""]));
  expect(Object.entries(anchors).filter(([, anchor]) => !anchor).map(([term]) => term)).toEqual([]);
  generated(ANCHORS, anchors);
});
