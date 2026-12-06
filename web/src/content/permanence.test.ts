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

/** Phrases that say something cannot be removed. */
export const PERMANENCE = new RegExp([
  String.raw`nothing (?:on (?:the|this) screen |here )?(?:deletes|removes)`,
  String.raw`no (?:button|way|control)s? (?:that |to )?(?:deletes?|removes?)`,
  String.raw`(?:cannot|can't|can not|not) be (?:deleted|removed)`,
  String.raw`never (?:changed or )?(?:removed|deleted)`,
  String.raw`stays until the lab's data is reset`,
].join("|"), "i");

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
    text.split("\n").forEach((line, index) => {
      if (!PERMANENCE.test(line)) return;
      const entry = entries.find(e => e.file === file && line.includes(e.contains));
      if (entry) used.add(entry);
      else problems.push(`${file}:${index + 1}: says something cannot be removed; check it against the deletion kinds and list it with why it holds: ${line.trim().slice(0, 160)}`);
    });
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
  });

  it("are each listed with the reason they are still true", () => {
    const files = Object.fromEntries(teachingFiles().map(file => [file, fs.readFileSync(path.join(root, file), "utf8")]));
    expect(permanenceProblems(files, allowlist as Entry[])).toEqual([]);
  });
});
