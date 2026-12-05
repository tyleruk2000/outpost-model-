/**
 * The drift test for the controls registry (lab-3uy, `docs/settings-inventory.md`),
 * run per feature so that agents working on different screens at once do not trip
 * over each other's unfinished files.
 *
 * A feature is a folder under `web/src/features/` (or `components`, `app`): its
 * controls are the ones the inventory script finds in that folder, and its entries
 * are in `<feature>.ts` here, with ids that start `<feature>.`. For each feature it
 * fails when:
 * - a control or acting button is neither linked to a registry entry nor on the
 *   feature's pending list (`pending/<feature>.json`);
 * - the pending list names a control that no longer needs it (it only shrinks), or
 *   holds more than the feature's ceiling (`CEILINGS`, which may only be lowered);
 * - a `data-no-explain` exemption is not in `exempt/<feature>.json` with its reason,
 *   or is on a submit button or a handler that looks as if it acts;
 * - an entry is missing a field or has an empty one, a `term` with no glossary entry,
 *   a link of the wrong kind, a label that differs from the control's, a lazy short
 *   line, a `source` path that does not exist, a recorded number its document does not
 *   hold, a default's reason that names no source, or is used by no control;
 * - `registry/<feature>.json`, the copy the server test reads, is out of date.
 *
 * Each feature's entry file is loaded on its own, inside that feature's tests, so a
 * file that does not compile fails only its own feature. Other features' entries are
 * read from their generated `registry/<feature>.json`.
 *
 * One feature only:  CONTROLS_FEATURE=train pnpm exec vitest run src/content/controls
 * Regenerate its copy: UPDATE_CONTROLS_REGISTRY=train pnpm exec vitest run src/content/controls
 *
 * Server-defined Train fields are linked by a computed id (`trainControlId`); the
 * server test `server/tests/test_controls_registry.py` checks those against every
 * model kind's fields.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { Choice, ControlExplanation, DraftExplanation } from "./types";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../../..");
const NO_REASON = "The code records no reason for this default.";
const OBSERVED = "Observed, not a reason:";

/**
 * The most controls (and, for train, server fields) each feature may leave pending.
 * Set on 5 December 2026 to the numbers then. Lower a ceiling when the coordinator
 * merges a feature's work; never raise one. A feature with no pending file has 0.
 */
const CEILINGS: Readonly<Record<string, number>> = {
  access: 5, app: 1, chat: 42, "coding-laboratory": 11, components: 11, datasets: 84, downloads: 16,
  embeddings: 73, explore: 69, fineTuning: 31, follow: 25, guides: 2, knowledge: 123, learn: 32,
  learning: 7, map: 1, microscope: 148, ngram: 29, recorder: 23, runs: 73, settings: 9, storage: 20,
  tiny: 53, tokenisers: 33, train: 44, tuning: 20,
};

interface InventoryRecord {
  file: string; line: number; component: string; type: string; label: string;
  nav?: string | null; explain: string | null; action: string | null; exempt: string | null;
  submit?: boolean; handler?: string;
}

interface Pending {
  /** Controls not yet explained, by `recordKey`, with how many share that key. */
  controls: Record<string, number>;
  /** Server-defined Train fields not yet explained, by registry id (checked by the server test). */
  serverFields?: string[];
}

/** An exemption: how many controls share the key, the reason they give, and why it holds. */
type Exemptions = Record<string, { count: number; reason: string; why: string }>;

// The same rules the script exports (`needsExplanation`, `recordKey`, `EXEMPT_REASONS`,
// `folderOf`), repeated here so that this test does not import a script from outside `web/src`.
const NEVER_ACTS = new Set(["tab", "link role", "disclosure (aria-expanded)", "help disclosure", "navigate()"]);
const EXEMPT_REASONS = new Set(["navigation", "disclosure", "paging", "view", "selection"]);
const needsExplanation = (r: InventoryRecord) => r.type !== "parse-error" &&
  !r.type.startsWith("wrapper:") && r.type !== "input:hidden" && !(r.type === "button" && r.nav && NEVER_ACTS.has(r.nav));
const recordKey = (r: InventoryRecord) => `${r.file} :: ${r.component} :: ${r.type} :: ${r.label}`;
function featureOf(file: string): string {
  const parts = file.split("/");
  const index = parts.indexOf("src");
  return parts[index + 1] === "features" ? parts[index + 2]! : parts[index + 1]!;
}

/** Words in a click handler that mean the button acts, so it cannot be exempted. */
const ACTS = /^(mutate|mutation|start|save|delete|remove|create|submit|send|upload|download|import|export|write|reset|clear|stop|cancel|train|copy|apply|rename)$/i;
const handlerActs = (handler: string) =>
  handler.split(/[^A-Za-z]+/).flatMap(word => word.split(/(?=[A-Z])/)).some(word => ACTS.test(word));

/**
 * Computed ids, allowed only where something else checks every value they can take.
 * Each entry: the expression's start, and the families of ids it produces.
 */
const DYNAMIC: { expression: RegExp; families: RegExp; checkedBy: string }[] = [
  { expression: /^\{trainControlId\("(gpt|embedding|minilm)", field\.name\)\}$/, families: /^train\.(gpt|embedding|minilm)\./,
    checkedBy: "server/tests/test_controls_registry.py (every field of every model kind)" },
];
const families = (id: string) => DYNAMIC.some(rule => rule.families.test(id));

const readJson = <T,>(file: string): T | undefined => fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) as T : undefined;
const namesIn = (folder: string, extension: string) => fs.existsSync(path.join(here, folder))
  ? fs.readdirSync(path.join(here, folder)).filter(name => name.endsWith(extension)).map(name => name.slice(0, -extension.length))
  : [];

function inventory(): InventoryRecord[] {
  const out = execFileSync(process.execPath, [path.join(root, "scripts/settings_inventory.mjs"), "--json"], {
    cwd: root, encoding: "utf8", maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(out) as InventoryRecord[];
}

/** Every name a glossary entry goes by, as `server/tests/test_docs.py` `_glossary_names` reads them. */
function glossaryNames(text: string): Set<string> {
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

/** Every string in an entry, with where it is, so an empty one can be named. */
function strings(value: unknown, at: string): [string, string][] {
  if (typeof value === "string") return [[at, value]];
  if (Array.isArray(value)) return value.flatMap((item, index) => strings(item, `${at}[${index}]`));
  if (value && typeof value === "object") return Object.entries(value).flatMap(([key, item]) => strings(item, `${at}.${key}`));
  return [];
}

/** Fields an entry must have at run time (`gather` accepts any export ending in `Controls`). */
function missingFields(entry: Record<string, unknown>): string[] {
  const has = (key: string) => key in entry && entry[key] !== undefined;
  const need = (keys: string[]) => keys.filter(key => !has(key));
  if (entry.kind === "action") return need(["label", "does", "undo", "connectsOut", "source"]);
  if (entry.kind === "draft") return need(["label", "short", "choices"]);
  if (entry.kind !== "setting") return ["kind"];
  const missing = need(["label", "short", "defaultValue", "defaultWhy", "range", "source"]);
  if (!has("choices") && !(has("up") && has("down"))) missing.push("up and down, or choices");
  if (!("term" in entry)) missing.push("term");
  else if (entry.term === null && !has("noTermReason")) missing.push("noTermReason");
  if (!has("measured") && !has("notMeasured")) missing.push("measured or notMeasured");
  return missing;
}

/** The repository paths a text names (`server/…`, `web/…`, `docs/…`, `scripts/…`, `e2e/…`). */
const pathsIn = (text: string) => [...text.matchAll(/\b(?:server|web|docs|scripts|e2e)\/[\w./-]*\w\.\w+/g)].map(match => match[0]);

/** The names a control may have for an entry: its label, or one of its choices (a button per choice). */
const namesFor = (entry: { label: string; choices?: readonly Choice[] }) => [entry.label, ...(entry.choices ?? []).map(([label]) => label)];
const literalLabel = (label: string) => label !== "" && !label.startsWith("{") && !label.startsWith("labelledby ") && !label.startsWith("(labelled inside");

const records = inventory();
const glossary = fs.readFileSync(path.join(root, "docs/glossary.md"), "utf8");
const glossaryTerms = glossaryNames(glossary);
const modules = import.meta.glob<Record<string, unknown>>(["./*.ts", "!./index.ts", "!./types.ts", "!./*.test.ts"]);
const moduleFeature = (file: string) => path.basename(file, ".ts");

type Generated = { controls: Record<string, ControlExplanation>; drafts: string[] };
/** Each feature's generated copy, so one feature can check a link into another without loading its file. */
const generatedCopies: Record<string, Generated> = Object.fromEntries(
  namesIn("registry", ".json").map(name => [name, readJson<Generated>(path.join(here, "registry", `${name}.json`))!]));

/** Every id any control links to, from the inventory alone. */
const usedIds = new Set<string>();
for (const record of records) {
  if (record.type.startsWith("wrapper:") && record.explain && !record.explain.startsWith("{")) usedIds.add(record.explain);
  const link = record.action ?? record.explain;
  if (link && !link.startsWith("{")) usedIds.add(link);
}

const features = [...new Set([
  ...Object.keys(modules).map(moduleFeature),
  ...namesIn("pending", ".json"), ...namesIn("exempt", ".json"), ...namesIn("registry", ".json"), ...namesIn("glossary-additions", ".md"),
  ...records.filter(record => record.type === "parse-error" || needsExplanation(record) || record.exempt).map(record => featureOf(record.file)),
])].sort();
const only = process.env.CONTROLS_FEATURE;
const update = process.env.UPDATE_CONTROLS_REGISTRY;

it("knows every feature it checks", () => {
  if (only) expect(features, `CONTROLS_FEATURE=${only} names no feature`).toContain(only);
  // A ceiling for a feature that no longer exists is left over: delete it.
  expect(Object.keys(CEILINGS).filter(name => !features.includes(name))).toEqual([]);
});

for (const feature of features) {
  const run = !only || only === feature;
  describe.runIf(run)(feature, () => {
    const moduleFile = `./${feature}.ts`;
    const registryFile = path.join(here, "registry", `${feature}.json`);
    const additionsFile = path.join(here, "glossary-additions", `${feature}.md`);
    const own = records.filter(record => featureOf(record.file) === feature);

    /** This feature's entries and drafts, loaded on their own. */
    async function load(): Promise<{ entries: Record<string, ControlExplanation>; drafts: Record<string, DraftExplanation> }> {
      const entries: Record<string, ControlExplanation> = {};
      const drafts: Record<string, DraftExplanation> = {};
      const loader = modules[moduleFile];
      if (!loader) return { entries, drafts };
      const exports = await loader();
      for (const [name, value] of Object.entries(exports)) {
        if (typeof value !== "object" || value === null) continue;
        const target = name.endsWith("Controls") ? entries : name.endsWith("Drafts") ? drafts : null;
        if (target) Object.assign(target, value);
      }
      return { entries, drafts };
    }

    /** The entry or draft for an id: this feature's own, else another's generated copy. */
    function lookup(id: string, mine: Awaited<ReturnType<typeof load>>): ControlExplanation | DraftExplanation | undefined {
      if (id.split(".")[0] === feature) return mine.entries[id] ?? mine.drafts[id];
      const copy = generatedCopies[id.split(".")[0]!];
      if (!copy) return undefined;
      return copy.controls[id] ?? (copy.drafts.includes(id) ? { kind: "draft", label: "", short: "", choices: [] } : undefined);
    }

    it("parses every screen file and loads its entry file", async () => {
      expect(own.filter(record => record.type === "parse-error").map(record => `${record.file}: ${record.label}`)).toEqual([]);
      await load();
    });

    it("links every control and acting button, or lists it as pending", async () => {
      const mine = await load();
      const problems: string[] = [];
      const waiting = new Map<string, number>();
      const exempted = new Map<string, InventoryRecord[]>();
      for (const record of own) {
        if (!needsExplanation(record)) continue;
        const key = recordKey(record);
        const where = `${record.file}:${record.line} (${record.label})`;
        if (record.exempt) {
          if (record.type !== "button") problems.push(`${where}: only a button may say data-no-explain; a control needs an entry`);
          else if (!EXEMPT_REASONS.has(record.exempt)) problems.push(`${where}: data-no-explain="${record.exempt}" is not one of ${[...EXEMPT_REASONS].join(", ")}`);
          else if (record.submit) problems.push(`${where}: a submit button acts; it needs an entry, not data-no-explain`);
          else if (record.handler && handlerActs(record.handler)) problems.push(`${where}: its handler ${record.handler} looks as if it acts; it needs an entry`);
          exempted.set(key, [...(exempted.get(key) ?? []), record]);
          continue;
        }
        const link = record.action ?? record.explain;
        if (!link) { waiting.set(key, (waiting.get(key) ?? 0) + 1); continue; }
        if (link.startsWith("{")) {
          if (!DYNAMIC.some(rule => rule.expression.test(link))) problems.push(`${where}: the computed id ${link} is not one the tests can check; use a literal id or add a rule to DYNAMIC`);
          continue;
        }
        const entry = lookup(link, mine);
        if (!entry) { problems.push(`${where}: "${link}" is not in the registry (or its feature's registry/<feature>.json is out of date)`); continue; }
        if (entry.kind === "draft") { waiting.set(key, (waiting.get(key) ?? 0) + 1); continue; }
        if (record.action && entry.kind !== "action") problems.push(`${where}: data-action="${link}" names a setting entry`);
        if (record.explain && !record.action && entry.kind !== "setting") problems.push(`${where}: data-explain="${link}" names an action entry`);
        if (literalLabel(record.label) && !namesFor(entry).includes(record.label)) {
          problems.push(`${where}: the control is named "${record.label}" but ${link}'s label is "${entry.label}"`);
        }
      }

      const pending = readJson<Pending>(path.join(here, "pending", `${feature}.json`));
      const unlisted: string[] = [];
      const stale: string[] = [];
      for (const [key, count] of waiting) {
        const listed = pending?.controls[key] ?? 0;
        if (count > listed) unlisted.push(`${key} (${count - listed} not explained)`);
      }
      for (const [key, listed] of Object.entries(pending?.controls ?? {})) {
        const count = waiting.get(key) ?? 0;
        if (listed > count) stale.push(`${key} (${listed - count} no longer pending: remove from pending/${feature}.json)`);
      }
      const remaining = [...waiting.values()].reduce((sum, count) => sum + count, 0) + (pending?.serverFields?.length ?? 0);
      // Printed directly: Vitest keeps console output of passing tests to itself.
      process.stdout.write(`Controls registry, ${feature}: ${Object.keys(mine.entries).length} entries; ${remaining} still pending (ceiling ${CEILINGS[feature] ?? 0}).\n`);
      expect(problems).toEqual([]);
      // A control here is new or changed: add a registry entry and link it (see README.md).
      expect(unlisted).toEqual([]);
      // The pending list only shrinks: delete these keys (or lower their counts).
      expect(stale).toEqual([]);
      // The pending list may not grow past its ceiling, and an empty one is deleted.
      expect(remaining, `${feature}: more pending than its ceiling`).toBeLessThanOrEqual(CEILINGS[feature] ?? 0);
      if (pending) expect(remaining, `pending/${feature}.json is empty: delete it and set its ceiling to 0`).toBeGreaterThan(0);

      // Every data-no-explain is listed, with its count and why, and nothing else is.
      const exemptions = readJson<Exemptions>(path.join(here, "exempt", `${feature}.json`)) ?? {};
      const found = Object.fromEntries([...exempted].map(([key, list]) => [key, { count: list.length, reason: list[0]!.exempt! }]));
      const listed = Object.fromEntries(Object.entries(exemptions).map(([key, item]) => [key, { count: item.count, reason: item.reason }]));
      expect(listed, `exempt/${feature}.json must list every data-no-explain in ${feature}, with its count and reason`).toEqual(found);
      expect(Object.entries(exemptions).filter(([, item]) => !item.why?.trim()).map(([key]) => key), "each exemption says why").toEqual([]);
    });

    it("fills every entry truthfully, with a real-world term from the glossary", async () => {
      const { entries, drafts } = await load();
      const additions = fs.existsSync(additionsFile) ? fs.readFileSync(additionsFile, "utf8") : "";
      const terms = new Set([...glossaryTerms, ...glossaryNames(additions)]);
      const otherShorts = new Map<string, string>();
      for (const [name, copy] of Object.entries(generatedCopies)) if (name !== feature) {
        for (const [id, entry] of Object.entries(copy.controls)) if (entry.kind === "setting") otherShorts.set(entry.short, id);
      }
      const problems: string[] = [];
      const seenShorts = new Map<string, string>();
      for (const [id, raw] of Object.entries({ ...entries, ...drafts })) {
        const entry = raw as ControlExplanation | DraftExplanation;
        if (id.split(".")[0] !== feature) problems.push(`${id}: an id in ${feature}.ts must start "${feature}."`);
        for (const missing of missingFields(entry as unknown as Record<string, unknown>)) problems.push(`${id}: no ${missing}`);
        for (const [at, text] of strings(entry, id)) if (text.trim() === "") problems.push(`${at}: empty`);
        if (entry.kind === "draft") continue;
        const sources = pathsIn(entry.source ?? "");
        if (sources.length === 0) problems.push(`${id}: source names no file`);
        for (const file of sources) if (!fs.existsSync(path.join(root, file))) problems.push(`${id}: source ${file} does not exist`);
        if (entry.kind !== "setting") continue;
        if (entry.short === entry.label) problems.push(`${id}: short repeats the label`);
        if (entry.short.length < 40) problems.push(`${id}: short is under 40 characters; name the mechanism`);
        const twin = seenShorts.get(entry.short) ?? otherShorts.get(entry.short);
        if (twin) problems.push(`${id}: short is the same as ${twin}'s`);
        seenShorts.set(entry.short, id);
        if (entry.up !== undefined && entry.up === entry.down) problems.push(`${id}: up and down say the same`);
        if (typeof entry.term === "string" && !terms.has(entry.term.toLowerCase())) {
          problems.push(`${id}: term "${entry.term}" is not a glossary heading or alias (docs/glossary.md, or glossary-additions/${feature}.md)`);
        }
        if (entry.defaultWhy.startsWith(NO_REASON)) {
          const rest = entry.defaultWhy.slice(NO_REASON.length).trim();
          if (rest && !rest.startsWith(OBSERVED)) problems.push(`${id}: after "${NO_REASON}" label any remark "${OBSERVED}"`);
        } else if (pathsIn(entry.defaultWhy).length === 0 && !/field text/.test(entry.defaultWhy)) {
          problems.push(`${id}: defaultWhy gives a reason but names no file or server field text; cite it, or start "${NO_REASON}"`);
        }
        if (entry.measured && "recorded" in entry.measured) {
          const doc = pathsIn(entry.measured.where).find(file => file.endsWith(".md"));
          if (!doc || !fs.existsSync(path.join(root, doc))) { problems.push(`${id}: measured.where names no document`); continue; }
          const text = fs.readFileSync(path.join(root, doc), "utf8");
          for (const [number] of entry.measured.recorded.matchAll(/\d+\.\d+/g)) {
            if (!text.includes(number)) problems.push(`${id}: ${number} is not in ${doc}`);
          }
          const headings = new Set([...text.matchAll(/^#+ (.+)$/gm)].map(match => match[1]!.trim()));
          for (const [, section] of entry.measured.where.matchAll(/"([^"]+)"/g)) {
            if (!headings.has(section!)) problems.push(`${id}: "${section}" is not a heading in ${doc}`);
          }
        }
      }
      expect(problems).toEqual([]);

      // Glossary additions wait here for the coordinator to merge them; once merged, delete them here.
      const merged = [...glossaryNames(additions)].filter(name => glossaryTerms.has(name));
      expect(merged, `already in docs/glossary.md: delete from glossary-additions/${feature}.md`).toEqual([]);
      for (const [, body] of additions.matchAll(/^### .+\n+([^#]*)/gm)) expect(body!.trim(), "each addition has a definition").not.toBe("");
    });

    it("uses every entry and every draft", async () => {
      const { entries, drafts } = await load();
      const unused = [...Object.keys(entries), ...Object.keys(drafts)].filter(id => !usedIds.has(id) && !families(id));
      expect(unused).toEqual([]);
      expect(Object.keys(drafts).filter(id => id in entries)).toEqual([]);
    });

    it("keeps registry/<feature>.json, the copy the server test reads, up to date", async () => {
      const { entries, drafts } = await load();
      const empty = Object.keys(entries).length === 0 && Object.keys(drafts).length === 0;
      const current = empty ? "" : `${JSON.stringify({ controls: entries, drafts: Object.keys(drafts).sort() }, null, 1)}\n`;
      if (update === feature || update === "1") {
        if (empty) fs.rmSync(registryFile, { force: true });
        else { fs.mkdirSync(path.dirname(registryFile), { recursive: true }); fs.writeFileSync(registryFile, current); }
      }
      // Regenerate with: UPDATE_CONTROLS_REGISTRY=<feature> CONTROLS_FEATURE=<feature> pnpm exec vitest run src/content/controls
      expect(fs.existsSync(registryFile) ? fs.readFileSync(registryFile, "utf8") : "", `registry/${feature}.json`).toBe(current);
    });
  });
}
