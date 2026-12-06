/**
 * A sentence telling the person that something cannot be deleted goes stale the day a
 * Delete button arrives: in December 2026 the help for model trees, embedding corpora,
 * MiniLM files, practice attempts and notes snapshots still said "no button deletes it"
 * after each had gained one. So every such phrase in control help, screens and guides
 * must be listed in `permanence-allowlist.json` with the reason it is still true, and an
 * entry that no longer matches anything fails too, so the list cannot rot.
 *
 * When this fails because you added a way to delete something, change the sentence; when
 * it fails because you wrote a new one, check it against `server/modellab/deletion_kinds.py`
 * and the screen, then list it with why it holds.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import allowlist from "./permanence-allowlist.json";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../..");

/** Phrases that say something cannot be removed; a space in a phrase matches any run of white space, line breaks included. */
export const PERMANENCE = new RegExp([
  String.raw`nothing (?:on (?:the|this) screen |here )?(?:deletes|removes)`,
  String.raw`no (?:button|way|control)s? (?:that |to )?(?:deletes?|removes?)`,
  String.raw`(?:cannot|can't|can not|not|only) be (?:deleted|removed)`,
  String.raw`never (?:changed or )?(?:removed|deleted)`,
  String.raw`stays until the lab's data is reset`,
  String.raw`until (?:Delete lab data|a data reset|a reset) removes`,
].join("|").replace(/ /g, String.raw`\s+`), "gi");

/** White space as one space, so a listed phrase is found however the file wraps it. */
const flat = (text: string) => text.replace(/\s+/g, " ");

type Entry = { file: string; contains: string; why: string };

/** Files whose words reach the person: control help, screens, explainers and guides. */
function teachingFiles(): string[] {
  const out: string[] = [];
  const walk = (dir: string, keep: (file: string) => boolean) => {
    for (const name of fs.readdirSync(path.join(root, dir))) {
      const rel = `${dir}/${name}`;
      if (name === "node_modules" || name === "registry" || rel === "docs/superpowers") continue;
      if (fs.statSync(path.join(root, rel)).isDirectory()) walk(rel, keep);
      else if (keep(rel)) out.push(rel);
    }
  };
  walk("web/src", file => /\.(?:ts|tsx)$/.test(file) && !/\.test\.tsx?$/.test(file));
  walk("docs", file => file.endsWith(".md"));
  return out.sort();
}

export function permanenceProblems(files: Record<string, string>, entries: readonly Entry[]): string[] {
  const problems: string[] = [];
  const used = new Set<Entry>();
  for (const [file, text] of Object.entries(files)) {
    for (const match of text.matchAll(PERMANENCE)) {
      const at = match.index;
      const start = text.lastIndexOf("\n", at) + 1;
      let end = text.indexOf("\n", at + match[0].length);
      if (end < 0) end = text.length;
      const lines = flat(text.slice(start, end)).trim();
      const around = flat(text.slice(Math.max(0, at - 300), at + match[0].length + 300));
      // The phrase's own lines first, so two listed sentences close together each find their entry.
      const mine = entries.filter(e => e.file === file);
      const entry = mine.find(e => lines.includes(flat(e.contains))) ?? mine.find(e => around.includes(flat(e.contains)));
      if (entry) used.add(entry);
      else problems.push(`${file}:${text.slice(0, at).split("\n").length}: says something cannot be removed; check it against the deletion kinds and list it with why it holds: ${lines.slice(0, 160)}`);
    }
  }
  for (const entry of entries) {
    if (!entry.why.trim()) problems.push(`${entry.file}: "${entry.contains}" gives no reason`);
    if (!used.has(entry)) problems.push(`${entry.file}: "${entry.contains}" is listed but no longer found; remove the entry`);
  }
  return problems;
}

describe("sentences that say something cannot be deleted", () => {
  it("are caught, and a listed one must still be there", () => {
    const entry = { file: "a.ts", contains: "no button to remove only this copy", why: "No deletion kind for it." };
    expect(permanenceProblems({ "a.ts": "nothing on the screen removes it" }, [])).toHaveLength(1);
    expect(permanenceProblems({ "a.ts": "The lab has no button that deletes a saved corpus version" }, [])).toHaveLength(1);
    expect(permanenceProblems({ "a.ts": "There is no button to remove only this copy." }, [entry])).toEqual([]);
    expect(permanenceProblems({ "a.ts": "Delete this tree removes it." }, [entry])).toEqual([`a.ts: "${entry.contains}" is listed but no longer found; remove the entry`]);
    // A guide wraps its lines, so a phrase split over two lines is caught too, with its line.
    expect(permanenceProblems({ "a.md": "Intro.\nSaved attempts cannot be\n  deleted here." }, [])).toEqual([
      "a.md:2: says something cannot be removed; check it against the deletion kinds and list it with why it holds: Saved attempts cannot be deleted here."]);
    expect(permanenceProblems({ "a.md": "Saved corpora can only be removed with Delete lab data." }, [])).toHaveLength(1);
    expect(permanenceProblems({ "a.ts": "Files that finished stay until Delete lab data removes them." }, [])).toHaveLength(1);
  });

  it("are each listed with the reason they are still true", () => {
    const files = Object.fromEntries(teachingFiles().map(file => [file, fs.readFileSync(path.join(root, file), "utf8")]));
    expect(permanenceProblems(files, allowlist as Entry[])).toEqual([]);
  });
});
