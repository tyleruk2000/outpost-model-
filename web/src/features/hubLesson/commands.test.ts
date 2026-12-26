/**
 * Step 4's commands with this computer's folders filled in, read back by real shells.
 * For random hostile folder names, each command the page would show is run by `bash`
 * (and by `zsh` where it is installed), with `cd` and `uv` replaced by functions that
 * print their arguments, so the test sees exactly the words the shell made of the text.
 * Every path the builder fills must come back as one argument, byte for byte; every
 * path it refuses must hold a character double quotes do not keep, or one a terminal
 * acts on when pasted.
 */
import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import reproduce from "../../../../examples/hub_models/reproduce.json";
import { stepCommands, UNQUOTABLE } from "./commands";

const has = (shell: string) => spawnSync("sh", ["-c", `command -v ${shell}`]).status === 0;

/** Characters a folder name can hold, weighted towards the ones shells treat specially. */
const HOSTILE = [..." '\";&|*?~#()[]{}<>=%^,:@+-", "é", "ß", "中", "😀", " ", "$", "`", "\\", "!", "\n", "\r", "\t", "\u0007", "\u001b", "\u007f"];
const PLAIN = [..."abcxyzABC019._"];

/** A small seeded generator, so a failure names a case that can be run again. */
function random(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function hostileFolder(next: () => number): string {
  const parts: string[] = [];
  const segments = 1 + Math.floor(next() * 3);
  for (let s = 0; s < segments; s += 1) {
    let name = next() < 0.3 ? "-" : "";
    const length = 1 + Math.floor(next() * 8);
    for (let i = 0; i < length; i += 1) {
      const pool = next() < 0.6 ? HOSTILE : PLAIN;
      name += pool[Math.floor(next() * pool.length)];
    }
    parts.push(name);
  }
  return `/${parts.join("/")}`;
}

/** The arguments a shell gives `cd` and `uv` for one command, split on the NUL each ends with. */
function words(shell: string, command: string): string[] {
  const script = `cd() { printf '%s\\0' "$@"; }\nuv() { printf '%s\\0' "$@"; }\n${command}\n`;
  const result = spawnSync(shell, ["-c", script], { encoding: "utf8", env: { PATH: process.env.PATH, HOME: "/nonexistent-home" } });
  expect(result.status, `${shell} failed on ${JSON.stringify(command)}: ${result.stderr}`).toBe(0);
  return result.stdout.split("\0").slice(0, -1);
}

const SHELLS = ["bash", "zsh"].filter(has);

describe("step 4's commands", () => {
  it.each(["bash", "zsh"])("%s is here to read them back", (shell) => {
    if (shell === "zsh" && !has("zsh")) return; // zsh is optional: macOS has it, a Linux runner may not.
    expect(has(shell)).toBe(true);
  });

  it("refuses exactly the characters double quotes do not keep and those a pasted terminal acts on", () => {
    for (const character of ["\"", "$", "`", "\\", "!", "\n", "\r", "\t", "\u0007", "\u001b", "\u007f"]) {
      expect(UNQUOTABLE.test(`/a${character}b`)).toBe(true);
    }
    for (const character of [..." ';&|*?~#()[]{}<>=%^,:@+-", "é", "中", "😀"]) expect(UNQUOTABLE.test(`/a${character}b`)).toBe(false);
  });

  it("keeps every filled path as one word, byte for byte, for random hostile folder names", () => {
    const next = random(20261221);
    const [, cdToolTemplate, syncTemplate, runTemplate] = ["", ...reproduce.commands];
    const runWords = (model: string, image: string) => runTemplate!.replace("{model}", model).replace("{image}", image);
    let filled = 0;
    let refused = 0;
    for (let case_ = 0; case_ < 300; case_ += 1) {
      const paths = { lab_folder: hostileFolder(next), model_folder: hostileFolder(next), example_picture: hostileFolder(next) };
      const built = stepCommands(paths, true);
      // The file's own commands without placeholders are shown as they are.
      expect(built.cdTool).toBe(cdToolTemplate);
      expect(built.sync).toBe(syncTemplate);
      for (const [name, path] of [["model", paths.model_folder], ["image", paths.example_picture]] as const) {
        expect(built.unfilled.includes(name)).toBe(UNQUOTABLE.test(path));
      }
      expect(built.cdLab === null).toBe(UNQUOTABLE.test(paths.lab_folder));
      for (const shell of SHELLS) {
        if (built.cdLab !== null) {
          expect(words(shell, built.cdLab), `${shell}: ${JSON.stringify(paths.lab_folder)}`).toEqual([paths.lab_folder]);
          filled += 1;
        } else {
          refused += 1;
        }
        if (built.unfilled.length === 0) {
          const said = words(shell, built.run);
          const want = words("bash", runWords("MODEL", "IMAGE")).map((word) =>
            word === "MODEL" ? paths.model_folder : word === "IMAGE" ? paths.example_picture : word);
          expect(said, `${shell}: ${JSON.stringify(paths)}`).toEqual(want);
          filled += 1;
        }
      }
    }
    // Both kinds of case were met, so the test exercised what it claims.
    expect(filled).toBeGreaterThan(50);
    expect(refused).toBeGreaterThan(20);
    // Each case starts a shell or two: 0.7 s alone, 8.2 s at a load average of 70 on 12 cores (26 December 2026).
  }, 60_000);

  it("fills real folders with spaces, both quotes' kin and shell punctuation", () => {
    for (const path of ["/Users/Jo Smith/Model lab", "/Users/o'brien/lab (copy)/data", "/tmp/a;b&c|d*e~f#g", "/Users/José/模型/😀", "/-leading/dash"]) {
      const built = stepCommands({ lab_folder: path, model_folder: path, example_picture: path }, true);
      expect(built.unfilled).toEqual([]);
      for (const shell of SHELLS) {
        expect(words(shell, built.cdLab!)).toEqual([path]);
        expect(words(shell, built.run).filter((word) => word === path)).toHaveLength(2);
      }
    }
  });

  it("leaves the placeholders, and no folder, when it is not to fill them", () => {
    const built = stepCommands({ lab_folder: "/app", model_folder: "/data/m", example_picture: "/data/p.jpg" }, false);
    expect(built.cdLab).toBeNull();
    expect(built.run).toBe(reproduce.commands[2]);
    expect(built.unfilled).toEqual([]);
  });
});
