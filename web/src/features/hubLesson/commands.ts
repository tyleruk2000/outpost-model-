/**
 * Step 4's commands: `examples/hub_models/reproduce.json`'s, with its two placeholders,
 * `{model}` and `{image}`, filled with this computer's folders, and a first `cd` into the
 * lab's folder. Each path goes inside the file's double quotes, which keep every character
 * as it is except `"`, `$`, backtick and backslash, and `!` (history in an interactive bash
 * or zsh). Control characters are refused as well: pasted into a terminal without bracketed
 * paste, a carriage return runs the line and a tab completes it. A path holding any of these
 * is not filled; its placeholder stays for the person to type. `commands.test.ts` reads the
 * filled commands back with real shells.
 */
import reproduce from "../../../../examples/hub_models/reproduce.json";

/** Characters a double-quoted shell word does not keep as they are, and control characters. */
export const UNQUOTABLE = /["$`\\!\u0000-\u001f\u007f]/;

export interface Folders { lab_folder: string; model_folder: string; example_picture: string }

export interface StepCommands {
  /** `cd "<the lab's folder>"`, or null when that folder cannot be written safely or is not to be filled. */
  cdLab: string | null;
  cdTool: string;
  sync: string;
  run: string;
  /** The placeholders left because their path holds a character the quotes do not keep. */
  unfilled: ("model" | "image")[];
}

/** The commands for this computer; `fill` false keeps every placeholder (the container's folders are its own). */
export function stepCommands(folders: Folders, fill: boolean): StepCommands {
  const paths = { model: folders.model_folder, image: folders.example_picture } as const;
  const unfilled = fill ? (Object.keys(paths) as ("model" | "image")[]).filter((name) => UNQUOTABLE.test(paths[name])) : [];
  const fillCommand = (command: string) => {
    let text = command;
    if (!fill) return text;
    for (const name of Object.keys(paths) as ("model" | "image")[]) {
      // A function as the replacement, so a `$&` or `$1` in a folder name is not read as a pattern.
      if (!unfilled.includes(name)) text = text.replace(`{${name}}`, () => paths[name]);
    }
    return text;
  };
  const [cdTool, sync, run] = reproduce.commands.map(fillCommand) as [string, string, string];
  const cdLab = fill && !UNQUOTABLE.test(folders.lab_folder) ? `cd "${folders.lab_folder}"` : null;
  return { cdLab, cdTool, sync, run, unfilled };
}
