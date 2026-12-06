/**
 * Every "In the code" reference in the control registry names something that exists.
 *
 * A control's `source` is shown under "In the code" in its help (`ControlHelp.tsx`). The
 * drift test (`controls.test.ts`) checks that each file it names exists; this test also
 * checks each name after the file: `path name, Class.method; path name (a remark)`. Text
 * in brackets is a remark and is not checked. Every other word after a path must be a
 * name (a function, class, constant or field, dotted for a method) that occurs as a whole
 * word in that file, so a function that was removed or renamed fails here, as
 * `storage_routes.py delete_tokeniser` should have when its route went.
 *
 * It reads the generated copies (`registry/<feature>.json`), which the drift test keeps
 * equal to each feature's entries.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../../..");

/** The source text without its bracketed remarks, nested ones included. */
export function withoutRemarks(text: string): string {
  let out = text;
  for (let before = ""; before !== out;) { before = out; out = out.replace(/\([^()]*\)/g, ""); }
  return out;
}

const PATH = /^((?:server|web|docs|scripts|e2e|examples|runtime)\/[\w./-]*\w\.\w+)(.*)$/;
const NAME = /^[A-Za-z_$][\w$-]*(?:\.[A-Za-z_$][\w$-]*)*$/;
/** Joining words that would pass as names: write a comma instead. */
const PROSE = new Set(["and", "or", "the", "of", "with", "in", "for", "then", "uses", "see"]);

/** What is wrong with one `source`, as readable lines; empty when every name is found. */
export function sourceProblems(source: string, read: (file: string) => string | null): string[] {
  const problems: string[] = [];
  for (const raw of withoutRemarks(source).split(";")) {
    const part = raw.trim();
    if (!part) continue;
    const match = PATH.exec(part);
    if (!match) { problems.push(`"${part}" does not start with a file path (put a remark in brackets)`); continue; }
    const [, file, rest] = match as unknown as [string, string, string];
    const text = read(file);
    if (text === null) { problems.push(`${file} does not exist`); continue; }
    for (const name of rest.split(/[,\s]+/).filter(Boolean)) {
      if (PROSE.has(name) || !NAME.test(name)) { problems.push(`${file}: "${name}" is not a name (put a remark in brackets)`); continue; }
      const missing = name.split(".").find(piece => !new RegExp(`(?<![\\w$])${piece.replace(/[$-]/g, "\\$&")}(?![\\w$])`).test(text));
      if (missing !== undefined) problems.push(`${file}: ${name} is not in the file`);
    }
  }
  return problems;
}

const readRepo = (file: string) => {
  const full = path.join(root, file);
  return fs.existsSync(full) && fs.statSync(full).isFile() ? fs.readFileSync(full, "utf8") : null;
};

describe("the control registry's In the code references", () => {
  it("finds a removed function, prose after a path, and accepts remarks in brackets", () => {
    const files: Record<string, string> = { "server/a.py": "def keep(): pass\nclass Lab:\n    def start(self): pass\n" };
    const read = (file: string) => files[file] ?? null;
    expect(sourceProblems("server/a.py keep, Lab.start (any remark; even with a semicolon)", read)).toEqual([]);
    expect(sourceProblems("server/a.py delete_tokeniser", read)).toEqual(["server/a.py: delete_tokeniser is not in the file"]);
    expect(sourceProblems("server/a.py Lab.stop", read)).toEqual(["server/a.py: Lab.stop is not in the file"]);
    expect(sourceProblems("server/a.py keep and keep", read)).toEqual(['server/a.py: "and" is not a name (put a remark in brackets)']);
    expect(sourceProblems("server/a.py keep; evaluation uses seed + 1", read)).toHaveLength(1);
    expect(sourceProblems("server/b.py keep", read)).toEqual(["server/b.py does not exist"]);
  });

  it("names, after each file, only things that file holds", () => {
    const problems: string[] = [];
    const folder = path.join(here, "registry");
    for (const name of fs.readdirSync(folder).filter(file => file.endsWith(".json")).sort()) {
      const copy = JSON.parse(fs.readFileSync(path.join(folder, name), "utf8")) as { controls: Record<string, { source?: string }> };
      for (const [id, entry] of Object.entries(copy.controls)) {
        for (const problem of sourceProblems(entry.source ?? "", readRepo)) problems.push(`${id}: ${problem}`);
      }
    }
    expect(problems).toEqual([]);
  });
});
