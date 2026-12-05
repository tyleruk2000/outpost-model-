#!/usr/bin/env node
/**
 * Lists every form control in the web app, for the settings inventory
 * (`docs/settings-inventory.md`).
 *
 * It parses each `.tsx` file under `web/src` (test files and `web/src/test/` left
 * out) with the OXC parser that Vite already installs (through rolldown), so it needs
 * no dependency of its own. It records:
 *
 * - native `<input>`, `<select>` and `<textarea>`;
 * - any element with `role` switch, slider, checkbox, radio, radiogroup, combobox
 *   or spinbutton;
 * - uses of the project's own control components (`WRAPPERS` below);
 * - every `<button>`, with a guess at whether it only navigates or discloses
 *   (`nav`), so the reader can classify it;
 * - every link that acts (`type: "link"`, `linkActs` below): an `<a>` (or router
 *   `<Link>`) with `download`, one marked `data-action` or linked by
 *   `<Explained action=…>`, and an `<a>` whose address names an export or a download
 *   (`…/export`, `…/download`, `?download=`). Such a link needs an entry like an
 *   acting button; a link that only goes somewhere is not recorded.
 *
 * For each: file, line, the enclosing component, a label (from `label`,
 * `aria-label`, `aria-labelledby`, an enclosing or `htmlFor` `<label>`, `title`,
 * `placeholder` or visible text), its type, and whether it carries
 * `aria-describedby`. The output is sorted, so a re-run on unchanged code prints the
 * same thing.
 *
 * Usage (from the repository root):
 *   node scripts/settings_inventory.mjs            # table and counts per feature folder
 *   node scripts/settings_inventory.mjs --json     # one JSON array, for a test or a diff
 *   node scripts/settings_inventory.mjs --counts   # counts only
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const web = path.join(root, "web");
const src = path.join(web, "src");

// rolldown is Vite's own dependency; resolve it from Vite's real folder (pnpm links).
const viteRequire = createRequire(fs.realpathSync(path.join(web, "node_modules/vite/package.json")));
const { parseAst } = await import(viteRequire.resolve("rolldown/parseAst"));

/**
 * The project's own control components. A use of one of these is a control; the
 * native element inside it is recorded too, marked `inWrapper`. Found by listing the
 * components that render a native control and are used from another component.
 * Components that render a whole form (TrainForm, PromptForm) are not wrappers: their
 * fields are recorded where they are drawn.
 */
export const WRAPPERS = {
  GenerationSettings: "temperature, top-k, maximum new tokens and seed (components/GenerationSettings.tsx)",
  PrivateModelConsent: "consent checkbox before a private model is used (components/PrivateModelConsent.tsx)",
  SettingRow: "one Train setting with its label, range and guidance (features/train/SettingRow.tsx)",
  FolderPicker: "folder chooser for a storage location (features/access/FolderPicker.tsx)",
  CheckpointPicker: "saved model and checkpoint picker (features/explore/CheckpointPicker.tsx)",
  ModelPicker: "model picker for the knowledge-base lab (features/knowledge/ModelPicker.tsx)",
  NumberField: "local number field, defined separately in three files (microscope, runs)",
  SourceField: "one labelled dataset source field (features/datasets/SourceFields.tsx)",
  StepSelect: "saved step picker (features/embeddings/ScratchControls.tsx, features/runs/TrainingLessonResult.tsx)",
  OccurrenceSelect: "occurrence picker (features/learn/TokeniserLessonTrace.tsx)",
  SplitSelect: "split picker (features/embeddings/Passages.tsx)",
  EncoderInputPicker: "encoder input picker (features/embeddings/ScratchControls.tsx)",
  SavedQuestionPicker: "saved question picker (features/embeddings/ScratchControls.tsx)",
  Scrubber: "step scrubber over a run (features/runs/Scrubber.tsx)",
  PythonEditor: "the experiment's Python source editor, drawn by CodeMirror (features/coding-laboratory/PythonEditor.tsx)",
};

/**
 * Shared components whose control's meaning depends on the caller: the caller passes
 * a literal registry id (`explain` for a control, `action` for a button that acts), or,
 * for buttons only, `noExplain="<reason>"`. The component spreads it on its own element
 * (`data-explain={explain}`, `data-action={action}`) and draws its help. A use with the
 * `when` prop is recorded at the call site as the element it draws, so the drift test
 * checks every caller; the element inside the component itself is marked `passed`.
 * `LessonTokenStrip` forwards its props to `TokenStrip`.
 */
export const PASSED_LINKS = {
  TokenStrip: { element: "role:listbox", link: "explain", when: "onSelect", file: "web/src/components/TokenStrip.tsx" },
  LessonTokenStrip: { element: "role:listbox", link: "explain", when: "onSelect", file: "web/src/features/learn/TokeniserLessonTrace.tsx" },
  BarList: { element: "button", link: "action", when: "onSelect", file: "web/src/components/BarList.tsx" },
  SignedBars: { element: "button", link: "action", when: "onSelect", file: "web/src/components/SignedBars.tsx" },
};

/** Words in a click handler that mean the button acts, so it cannot be exempted. */
const ACTS = /^(mutate|mutation|start|save|delete|remove|create|submit|send|upload|download|import|export|write|reset|clear|stop|cancel|train|copy|apply|rename)$/i;
const STRING_OR_COMMENT = /("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|\/\*[\s\S]*?\*\/|\/\/[^\n]*/g;
/** A handler's source without comments, and with the text of its strings left out. */
const codeOnly = (text) => text.replace(STRING_OR_COMMENT, (match, string) => (string ? '""' : " "));
const wordsOf = (identifier) => identifier.split(/_|(?=[A-Z])/).filter(Boolean);

/**
 * `code` with the arguments of every React state setter call (`setOpen(…)`) left out:
 * a setter, and the updater it is given, only compute the next state (React requires an
 * updater to be pure), so `setWhole(set => { next.delete(i); … })` does not act.
 */
function setterArgumentsLeftOut(code) {
  let out = "";
  let at = 0;
  for (const match of code.matchAll(/\bset[A-Z][\w$]*\s*\(/g)) {
    if (match.index < at) continue;
    let depth = 1;
    let end = match.index + match[0].length;
    for (; end < code.length && depth > 0; end += 1) {
      if (code[end] === "(") depth += 1;
      else if (code[end] === ")") depth -= 1;
    }
    out += code.slice(at, match.index + match[0].length) + ")";
    at = end;
  }
  return out + code.slice(at);
}

/**
 * Whether a click handler's source looks as if it acts. Comments and string contents
 * are ignored, and identifiers are read whole:
 * - a function it calls, or the handler itself when it is a bare reference
 *   (`onClick={save}`), acts when any of its words is an acting verb (`save(`,
 *   `mutation.mutate(`, `props.onDelete(`, `startRun(`), except a React state setter
 *   (`setPageStart(`), which only changes what is shown;
 * - what a state setter is given is left out (`setterArgumentsLeftOut`);
 * - any other identifier acts when its first word is one (`startRun` passed along),
 *   but not when it is an object key (`{ cancelRefetch: false }`), and a later word
 *   does not count (`pageStart`, `byte_start`).
 */
export function handlerActs(handler) {
  const code = setterArgumentsLeftOut(codeOnly(handler));
  const setter = (name) => /^set[A-Z]/.test(name);
  const bare = /^\{\s*([\w$.]+)\s*\}$/.exec(code.trim());
  const called = [...code.matchAll(/([A-Za-z_$][\w$]*)\s*\(/g)].map((match) => match[1]);
  if ([...called, ...(bare ? bare[1].split(".") : [])].some((name) => !setter(name) && wordsOf(name).some((word) => ACTS.test(word)))) return true;
  const keys = /(?<=[{,]\s*)[A-Za-z_$][\w$]*(?=\s*:)/g;
  const referenced = [...code.replace(keys, " ").matchAll(/[A-Za-z_$][\w$]*/g)].map((match) => match[0]);
  return referenced.some((name) => !setter(name) && ACTS.test(wordsOf(name)[0] ?? ""));
}

/**
 * Calls a disclosure or navigation may make and still be left out without a mark. A
 * helper such as `showCoordinates` or `toggleRow` is not on it, whatever its name: it
 * may read from the server first, so its button needs a reason or an entry.
 */
const QUIET = /^(if|set[A-Z][\w$]*|navigate|focus|blur|preventDefault|stopPropagation|scrollIntoView|requestAnimationFrame)$/;

/**
 * Whether a handler calls only state setters, `navigate` and focus: a disclosure or
 * navigation whose handler calls anything else
 * (reads from the server, `onExplain`) is not left out silently; it needs an entry or
 * a `data-no-explain` reason.
 */
export function handlerQuiet(handler) {
  const code = setterArgumentsLeftOut(codeOnly(handler));
  const bare = /^\{\s*([\w$.]+)\s*\}$/.exec(code.trim());
  if (bare) return QUIET.test(bare[1].split(".").at(-1));
  return [...code.matchAll(/([A-Za-z_$][\w$]*)\s*\(/g)].every((match) => QUIET.test(match[1]));
}

/** The source of a JSX attribute's expression, as written (comments kept), or "". */
function rawAttribute(opening, code, wanted) {
  const attribute = opening.attributes.find((item) => item.type === "JSXAttribute" && jsxName(item.name) === wanted);
  const value = attribute?.value;
  if (!value) return "";
  return value.type === "JSXExpressionContainer" ? `{${code.slice(value.expression.start, value.expression.end)}}` : code.slice(value.start, value.end);
}

/**
 * Whether a link downloads or exports, so it acts and needs an entry: it says
 * `download`, it is marked `data-action` (literally, or by spreading the render
 * argument of an enclosing `<Explained>`), or it is an `<a>` whose address names an
 * export or a download. A link is better than a button that clicks a hidden link: it
 * can be opened, copied and middle-clicked, so it is recorded as it is.
 */
export function linkActs(tag, a, explained) {
  if (a.download !== undefined || a["data-action"] !== undefined) return true;
  if (explained?.param && (a["{...}"] ?? []).includes(`{...${explained.param}}`)) return true;
  return tag === "a" && typeof a.href === "string" && /\/(export|download)\b|[?&]download=/i.test(a.href);
}

const ROLES = new Set(["switch", "slider", "checkbox", "radio", "radiogroup", "combobox", "spinbutton", "listbox"]);
const NATIVE = new Set(["input", "select", "textarea"]);

function walkFiles(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (full === path.join(src, "test")) continue;
      walkFiles(full, out);
    } else if (entry.name.endsWith(".tsx") && !entry.name.endsWith(".test.tsx")) {
      out.push(full);
    }
  }
  return out;
}

function lineStarts(text) {
  const starts = [0];
  for (let i = 0; i < text.length; i += 1) if (text[i] === "\n") starts.push(i + 1);
  return starts;
}

function lineOf(starts, offset) {
  let lo = 0;
  let hi = starts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (starts[mid] <= offset) lo = mid;
    else hi = mid - 1;
  }
  return lo + 1;
}

function jsxName(name) {
  if (!name) return "";
  if (name.type === "JSXIdentifier") return name.name;
  if (name.type === "JSXMemberExpression") return `${jsxName(name.object)}.${name.property.name}`;
  if (name.type === "JSXNamespacedName") return `${name.namespace.name}:${name.name.name}`;
  return "";
}

const squash = (text) => text.replace(/\s+/g, " ").trim();

function attrs(opening, code) {
  const result = {};
  for (const attribute of opening.attributes) {
    if (attribute.type !== "JSXAttribute") {
      // Every spread, as written (`{...control}`), so a link can name the one it needs.
      (result["{...}"] ??= []).push(squash(code.slice(attribute.start, attribute.end)));
      continue;
    }
    const name = jsxName(attribute.name);
    const value = attribute.value;
    if (value === null) result[name] = true;
    else if (value.type === "Literal") result[name] = String(value.value);
    else if (value.type === "JSXExpressionContainer") {
      const expression = value.expression;
      if (expression.type === "Literal") result[name] = String(expression.value);
      else if (expression.type === "TemplateLiteral" && expression.expressions.length === 0) result[name] = expression.quasis.map((q) => q.value.cooked).join("");
      else result[name] = `{${squash(code.slice(expression.start, expression.end))}}`;
    } else result[name] = squash(code.slice(value.start, value.end));
  }
  return result;
}

/** The visible text of an element: its JSX text, with expressions shown as `{…}`. */
function textOf(node, code) {
  if (!node) return "";
  if (node.type === "JSXText") return node.value;
  if (node.type === "JSXExpressionContainer") {
    const expression = node.expression;
    if (expression.type === "JSXEmptyExpression") return "";
    if (expression.type === "Literal") return String(expression.value);
    if (expression.type === "TemplateLiteral" && expression.expressions.length === 0) return expression.quasis.map((q) => q.value.cooked).join("");
    return `{${squash(code.slice(expression.start, expression.end)).slice(0, 60)}}`;
  }
  if (node.type === "JSXElement" || node.type === "JSXFragment") {
    if (node.type === "JSXElement") {
      const a = attrs(node.openingElement, code);
      if (a["aria-hidden"] === "true" || a["aria-hidden"] === true) return "";
      // A control inside a label is not part of the label's name (its options are not).
      if (NATIVE.has(jsxName(node.openingElement.name))) return "";
    }
    return node.children.map((child) => textOf(child, code)).join(" ");
  }
  return "";
}

function children(node) {
  const out = [];
  for (const key of Object.keys(node)) {
    if (key === "parent") continue;
    const value = node[key];
    if (Array.isArray(value)) {
      for (const item of value) if (item && typeof item.type === "string") out.push(item);
    } else if (value && typeof value.type === "string") out.push(value);
  }
  return out;
}

/** The name of a function node, when it is a component or a named helper. */
function functionName(node, parent) {
  if ((node.type === "FunctionDeclaration" || node.type === "FunctionExpression") && node.id) return node.id.name;
  if (parent?.type === "VariableDeclarator" && parent.id?.type === "Identifier") return parent.id.name;
  if (parent?.type === "Property" && parent.key?.type === "Identifier") return parent.key.name;
  return null;
}

/** Why a button looks like navigation, a disclosure, a tab or paging, or null. */
function navReason(a, label, onClick) {
  if (a.role === "tab") return "tab";
  if (a.role === "menuitem" || a.role === "link") return "link role";
  if (a["aria-expanded"] !== undefined) return "disclosure (aria-expanded)";
  if (/^help with /i.test(label)) return "help disclosure";
  if (/\bnavigate\(/.test(onClick)) return "navigate()";
  if (/^\s*(next|previous|back|earlier|later|first|last|close|show|hide|more|fewer|less|open|page|go to|scroll|jump|see|view|read|step forward|step back|←|→)\b/i.test(label)) return "label reads as navigation";
  if (/\bset(Page|Tab|Open|Expanded|Index|Step|Stage|Selected|Selection|View|Mode|Panel|Show|Visible)\w*\(/.test(onClick)) return "changes view state only";
  return null;
}

function scanFile(file) {
  const code = fs.readFileSync(file, "utf8");
  const relative = path.relative(root, file).split(path.sep).join("/");
  let ast;
  try {
    ast = parseAst(code, { lang: "tsx" }, file);
  } catch (error) {
    // A file being edited may not parse. Say so in one record, so that a test can
    // report it for that file's feature alone instead of failing for every feature.
    return [{ file: relative, line: 0, component: "(module)", type: "parse-error", label: String(error?.message ?? error).split("\n")[0].slice(0, 200),
      describedBy: null, inWrapper: false, explain: null, action: null, exempt: null }];
  }
  const starts = lineStarts(code);
  const records = [];

  // Labels attached by htmlFor, keyed by the id expression's source text.
  const labelFor = new Map();
  (function collect(node) {
    if (node.type === "JSXElement" && jsxName(node.openingElement.name) === "label") {
      const a = attrs(node.openingElement, code);
      if (a.htmlFor) labelFor.set(a.htmlFor, squash(textOf(node, code)));
    }
    for (const child of children(node)) collect(child);
  })(ast);

  function visit(node, parent, stack) {
    let scope = stack;
    if (node.type === "FunctionDeclaration" || node.type === "FunctionExpression" || node.type === "ArrowFunctionExpression") {
      const name = functionName(node, parent);
      if (name) {
        scope = [...stack, name];
        scope.labelText = stack.labelText;
        scope.explained = stack.explained;
      }
    }
    if (node.type === "JSXElement") {
      const opening = node.openingElement;
      const tag = jsxName(opening.name);
      const a = attrs(opening, code);
      const role = typeof a.role === "string" ? a.role : "";
      let kind = null;
      if (NATIVE.has(tag)) kind = tag === "input" ? `input:${a.type ?? "text"}` : tag;
      else if (ROLES.has(role)) kind = `role:${role}`;
      else if (tag in WRAPPERS) kind = `wrapper:${tag}`;
      else if (tag === "button" || role === "button") kind = "button";
      else if ((tag === "a" || tag === "Link") && linkActs(tag, a, scope.explained)) kind = "link";
      if (kind) {
        const enclosingLabel = scope.labelText ?? null;
        const visible = squash(textOf(node, code));
        const label =
          a.label ?? a["aria-label"] ?? (a["aria-labelledby"] ? `labelledby ${a["aria-labelledby"]}` : null) ??
          (a.id && labelFor.has(a.id) ? labelFor.get(a.id) : null) ?? enclosingLabel ??
          (visible || null) ?? a.title ?? a.placeholder ?? a.name ??
          (tag in WRAPPERS ? `(labelled inside: ${WRAPPERS[tag]})` : "");
        const onClick = typeof a.onClick === "string" ? a.onClick : "";
        const component = scope.filter((name) => /^[A-Z]/.test(name)).at(-1) ?? scope.at(-1) ?? "(module)";
        const inWrapper = scope.some((name) => name in WRAPPERS) && !kind.startsWith("wrapper:");
        // The link to the explanation registry (`web/src/content/controls`): a
        // `data-explain` or `data-action` attribute on the control (an `explain` prop on
        // a wrapper), or the `<Explained id=…>` or `<Explained action=…>` around it, but
        // only for the element that spreads the render function's argument
        // (`{...control}`): another control nested inside is not linked by it.
        const spreads = a["{...}"] ?? [];
        const enclosing = scope.explained && spreads.includes(`{...${scope.explained.param}}`) ? scope.explained : {};
        const record = {
          file: relative,
          line: lineOf(starts, node.start),
          component,
          type: kind,
          label: squash(String(label)).slice(0, 120),
          describedBy: a["aria-describedby"] ?? null,
          inWrapper,
          explain: a["data-explain"] ?? (tag in WRAPPERS ? a.explain : undefined) ?? enclosing.explain ?? null,
          action: a["data-action"] ?? enclosing.action ?? null,
          exempt: a["data-no-explain"] ?? null,
        };
        if (kind === "button") {
          record.nav = navReason(a, record.label, onClick);
          // For the exemption check: a submit button, what its click handler calls, and
          // whether that looks as if it acts (comments left out).
          const handler = rawAttribute(opening, code, "onClick");
          record.submit = a.type === "submit";
          record.handler = squash(codeOnly(handler)).slice(0, 200);
          record.acts = handlerActs(handler);
          record.quiet = handlerQuiet(handler);
        }
        if (role) record.role = role;
        // Inside a component that takes its link from the caller: the callers are checked.
        const passing = Object.entries(PASSED_LINKS).find(([name, rule]) => rule.file === relative && scope.includes(name) && rule.element === kind);
        if (passing) {
          const [, rule] = passing;
          const link = rule.link === "explain" ? record.explain : record.action;
          if (link === `{${rule.link}}`) record.passed = true;
        }
        records.push(record);
      }
      // A use of a component that takes its link from the caller, recorded as the
      // element it draws, with the caller's literal id (or exemption).
      const rule = PASSED_LINKS[tag];
      if (rule && a[rule.when] !== undefined && rule.file !== relative) {
        const named = typeof a.label === "string" ? a.label : "";
        const handler = rawAttribute(opening, code, rule.when);
        const record = {
          file: relative,
          line: lineOf(starts, node.start),
          component: scope.filter((name) => /^[A-Z]/.test(name)).at(-1) ?? scope.at(-1) ?? "(module)",
          type: rule.element,
          // A row button is named by its row, so its name is not a fixed label.
          label: squash(rule.element === "button" ? `(labelled inside: each row of ${named})` : named).slice(0, 120),
          describedBy: null,
          inWrapper: false,
          explain: rule.link === "explain" && a.explain !== undefined ? String(a.explain) : null,
          action: rule.link === "action" && a.action !== undefined ? String(a.action) : null,
          exempt: a.noExplain ?? null,
          passedTo: tag,
        };
        if (rule.element === "button") {
          record.nav = null;
          record.submit = false;
          record.handler = squash(codeOnly(handler)).slice(0, 200);
          record.acts = handlerActs(handler);
          record.quiet = handlerQuiet(handler);
        }
        records.push(record);
      }
      if (tag === "label") {
        const labelScope = [...scope];
        labelScope.labelText = squash(textOf(node, code)).slice(0, 120);
        labelScope.explained = scope.explained;
        for (const child of children(node)) visit(child, node, labelScope);
        return;
      }
      if (tag === "Explained") {
        const explainedScope = Object.assign([...scope], { labelText: scope.labelText });
        // The render function's argument, `{control => …}`: only what spreads it is linked.
        const render = node.children.find((child) => child.type === "JSXExpressionContainer")?.expression;
        const param = render?.params?.[0]?.type === "Identifier" ? render.params[0].name : null;
        explainedScope.explained = { explain: typeof a.id === "string" ? a.id : null, action: typeof a.action === "string" ? a.action : null, param };
        for (const child of children(node)) visit(child, node, explainedScope);
        return;
      }
    }
    for (const child of children(node)) {
      const next = Object.assign([...scope], { labelText: scope.labelText, explained: scope.explained });
      visit(child, node, next);
    }
  }
  visit(ast, null, []);
  return records;
}

/**
 * Buttons left out of the explanation check without a mark in the source: they
 * cannot act, because they are tabs, links, disclosures, help buttons or navigation
 * calls. Every other button, and every native and role control, needs an entry in
 * the registry, or a `data-no-explain` reason (buttons only), or a place on the
 * pending list.
 */
const NEVER_ACTS = new Set(["tab", "link role", "disclosure (aria-expanded)", "help disclosure", "navigate()"]);

/** The reasons a button may give in `data-no-explain="…"` for having no entry. */
export const EXEMPT_REASONS = {
  navigation: "goes to another screen or place on the page",
  disclosure: "shows or hides something already on the page",
  paging: "shows more or another page of a list already fetched",
  view: "changes only what is shown, nothing saved and nothing started",
  selection: "chooses which saved item, row or token to show, changing nothing saved and starting nothing",
};

/** Whether a record must be linked to the registry (or be on the pending list). */
export function needsExplanation(record) {
  if (record.type === "parse-error") return false; // reported on its own
  if (record.type.startsWith("wrapper:")) return false; // the controls inside it are counted
  if (record.type === "input:hidden") return false;
  if (record.passed) return false; // each caller is recorded and checked instead
  // A tab, link, disclosure or navigation whose handler does anything more than show,
  // hide or go somewhere (a disclosure that downloads at once, a confirmation that
  // deletes and then navigates, one that reads from the server) still needs an entry,
  // or a data-no-explain reason.
  // A tab only switches the panel shown, so it needs only not to act.
  if (record.type === "button" && record.nav && NEVER_ACTS.has(record.nav) && !record.acts && (record.quiet || record.nav === "tab")) return false;
  return true;
}

/**
 * A record's key for the pending list: stable when lines move, because it is the
 * file, the enclosing component, the control's type and its label, without a line.
 * Records that share a key are counted.
 */
export function recordKey(record) {
  return `${record.file} :: ${record.component} :: ${record.type} :: ${record.label}`;
}

/** The feature folder a file belongs to: `features/<name>`, or `components`, `app`. */
export function folderOf(file) {
  const parts = file.split("/");
  const index = parts.indexOf("src");
  if (parts[index + 1] === "features") return `features/${parts[index + 2]}`;
  return parts[index + 1];
}

export function inventory() {
  const records = walkFiles(src).flatMap(scanFile);
  records.sort((x, y) => x.file.localeCompare(y.file) || x.line - y.line || x.type.localeCompare(y.type));
  return records;
}

function main() {
  const records = inventory();
  const mode = process.argv[2];
  if (mode === "--json") {
    process.stdout.write(`${JSON.stringify(records, null, 1)}\n`);
    return;
  }
  if (mode !== "--counts") {
    for (const r of records) {
      const flags = [r.inWrapper ? "in-wrapper" : "", r.nav ? `nav:${r.nav}` : "", r.describedBy ? "described" : ""].filter(Boolean).join(",");
      console.log(`${r.file}:${r.line}\t${r.component}\t${r.type}\t${r.label}\t${flags}`);
    }
    console.log("");
  }
  const byFolder = new Map();
  for (const r of records) {
    const folder = folderOf(r.file);
    const row = byFolder.get(folder) ?? { controls: 0, buttons: 0, navButtons: 0 };
    if (r.type === "button") {
      if (r.nav) row.navButtons += 1;
      else row.buttons += 1;
    } else row.controls += 1;
    byFolder.set(folder, row);
  }
  console.log("folder\tcontrols\tbuttons (not flagged nav)\tbuttons flagged nav/disclosure");
  const total = { controls: 0, buttons: 0, navButtons: 0 };
  for (const [folder, row] of [...byFolder].sort((x, y) => x[0].localeCompare(y[0]))) {
    console.log(`${folder}\t${row.controls}\t${row.buttons}\t${row.navButtons}`);
    for (const key of Object.keys(total)) total[key] += row[key];
  }
  console.log(`total\t${total.controls}\t${total.buttons}\t${total.navButtons}`);
}

if (process.argv[1] && fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) main();
