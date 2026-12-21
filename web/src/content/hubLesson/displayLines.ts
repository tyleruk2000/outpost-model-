/**
 * The code step's pinned examples (Use a model from the Hub, lab-5rj.4, plan task 8).
 *
 * Each example is an excerpt of library code kept byte for byte in
 * `examples/hub_models/pinned/` (a docstring or a Markdown block, with its `>>> ` and
 * `... ` prompts). `displayLines` applies the page's display rule to it: drop the common
 * indentation, then a leading `>>> ` or `... ` (a bare `>>>` or `...` is an empty
 * line); a line with no prompt is printed output, not code. Line numbers are the
 * upstream file's own.
 *
 * The explanations are written by hand, one for each code line or small group of lines,
 * and `excerpts.test.ts` ties each to the exact text and numbers of the lines it names.
 */

export type LineKind = "code" | "output" | "blank";

export interface DisplayLine {
  text: string;
  kind: LineKind;
  /** The line's number in the upstream file. */
  sourceLine: number;
}

/**
 * The four things a transformers example like these two does, in order. Not numbered, so
 * they are not read as the lesson's own steps.
 */
export type ExampleStep = "load" | "prepare" | "call" | "use";

export const STEP_NAMES: Record<ExampleStep, string> = {
  load: "Load: the libraries, the processor and the model",
  prepare: "Prepare the inputs",
  call: "Call the model",
  use: "Use the output: turn it into something useful",
};

/** A word in an explanation linked to a glossary entry at its first use there: [word as written, entry]. */
export type GlossedWord = readonly [word: string, term: string];

interface Explained {
  /** The first and last upstream line explained (the same for one line). */
  lines: readonly [first: number, last: number];
  /** Those lines as displayed, joined with "\n". */
  text: string;
  step: ExampleStep;
  /** The file and lines of the library, or the lab's file, each claim was checked against. */
  source: string;
  terms?: readonly GlossedWord[];
}

/**
 * A code line, purpose first: why it is there (and what goes wrong without it), what it
 * does, what goes in and what comes out. Text in `backticks` is shown as code.
 */
export interface CodeExplanation extends Explained {
  kind: "code";
  why: string;
  what: string;
  goesIn: string;
  comesOut: string;
  /** Where the lab teaches the same idea on its own model. */
  seeInLab?: { label: string; href: string };
  /** The run's measured tensors this line makes: "<stage>.<name>", as the child's `stages` record them. */
  measuredKeys?: readonly string[];
}

/** A line the library's example prints: what it shows and why it is printed. */
export interface OutputExplanation extends Explained {
  kind: "output";
  what: string;
  why: string;
}

export type ExplainedLine = CodeExplanation | OutputExplanation;

export interface PinnedExample {
  /** "CLIPSeg" or "SAM 3". */
  model: string;
  repository: string;
  /** The transformers tag, file and lines the excerpt was copied from. */
  tag: string;
  path: string;
  firstLine: number;
  lastLine: number;
  verbatim: string;
  display: DisplayLine[];
  explanations: ExplainedLine[];
  /** True for an example the lab explains but does not run. */
  notRun: boolean;
}

const PROMPT = /^(?:>>>|\.\.\.)(?: |$)/;

/** The display rule, applied to a verbatim excerpt whose first line is `firstLine` upstream. */
export function displayLines(verbatim: string, firstLine = 1): DisplayLine[] {
  const raw = verbatim.replace(/\n$/, "").split("\n");
  const indents = raw.filter((line) => line.trim() !== "").map((line) => line.length - line.trimStart().length);
  const common = indents.length ? Math.min(...indents) : 0;
  return raw.map((line, index) => {
    const sourceLine = firstLine + index;
    const unindented = line.slice(common);
    if (unindented.trim() === "") return { text: "", kind: "blank", sourceLine };
    const prompt = unindented.match(PROMPT);
    if (!prompt) return { text: unindented, kind: "output", sourceLine };
    const text = unindented.slice(prompt[0].length);
    return text.trim() === "" ? { text: "", kind: "blank", sourceLine } : { text, kind: "code", sourceLine };
  });
}
