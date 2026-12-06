/**
 * Explore's state lives in the address, so a link from a run ("Open in Explore") lands
 * on that checkpoint and any view can be bookmarked:
 * `/explore?run=<id>&step=<n>&text=<prompt>&pos=<index>&panel=<name>`, and for
 * Compare the second checkpoint and its own chosen token, `run2=<id>&step2=<n>&pos2=<index>`.
 *
 * `off=h0.1,m2,b3&mode=mean` switches parts of the model off (see `ablation.ts`): the
 * odds and Step through then use the damaged model.
 *
 * `ids=<id>,<id>,…` gives the prompt as token ids, which win over `text`: Chat links
 * here with the very tokens the model read and wrote, which the text would not always
 * cut back into (`text` comes too, for the prompt box).
 *
 * Surprise keeps what it scores and what it compares with: `ssrc=validation|training|prompt|own|history`,
 * `stext=<text>` for a text of one's own (short enough for an address), and
 * `scmp=<run>:<step>` for the second checkpoint. Neurons keeps the open one:
 * `nlayer=<n>&neuron=<n>`, both counted from 0 as the server counts them.
 *
 * With no `run`, Explore opens the newest available run with saved weights. Its
 * latest saved step, a short default prompt and the last token are the defaults.
 */

import type { RunInfo } from "../../api/types";

/** The panels, in the order data flows through the model. */
export const SECTIONS = ["tokens", "embeddings", "attention", "layers", "neurons", "odds", "attribution", "surprise", "walkthrough", "step", "compare"] as const;
export type Section = (typeof SECTIONS)[number];

/**
 * The panels grouped by the question each answers, in the order the page offers them:
 * the panel index (`PanelIndex.tsx`) lists them so, Explore shows one at a time, and
 * the previous and next panel follow this order.
 */
export const PANEL_QUESTIONS: { question: string; panels: Section[] }[] = [
  { question: "What will it say next?", panels: ["odds", "step"] },
  { question: "What does it read?", panels: ["tokens", "embeddings"] },
  { question: "Where is it looking?", panels: ["attention", "layers"] },
  { question: "Why did it say that?", panels: ["attribution", "neurons", "walkthrough"] },
  { question: "How sure was it?", panels: ["surprise", "compare"] },
];

/** `panels` in the order of the questions. */
export function panelOrder(panels: readonly Section[]): Section[] {
  return PANEL_QUESTIONS.flatMap((group) => group.panels).filter((section) => panels.includes(section));
}

/**
 * The panel Explore shows: the one the address names, if this model has it; else the
 * one whose own settings the address carries (an older link to Compare, Surprise,
 * Neurons or switched-off parts, made when every panel was on one long page); else the
 * next-token odds, or the first panel this model has.
 */
export function shownPanel(params: ExploreParams, panels: readonly Section[]): Section {
  const has = (section: Section) => panels.includes(section);
  if (params.panel !== null && has(params.panel)) return params.panel;
  if (params.run2 !== null && has("compare")) return "compare";
  if ((params.ssrc !== null || params.stext !== null || params.scmp !== null) && has("surprise")) return "surprise";
  if ((params.nlayer !== null || params.neuron !== null) && has("neurons")) return "neurons";
  if (params.off !== null && has("attribution")) return "attribution";
  return panelOrder(panels)[0] ?? "tokens";
}

export interface ExploreParams {
  run: string | null;
  step: number | null;
  /** The prompt as submitted; null for the default. */
  text: string | null;
  /** The prompt as token ids, used instead of `text` when given; null for none. */
  ids: number[] | null;
  /** The chosen token's index; null for the last. */
  pos: number | null;
  panel: Section | null;
  /** Compare's second checkpoint: its run (none chosen yet when null), and its step (null for the latest). */
  run2: string | null;
  step2: number | null;
  /** Compare's second side's own chosen token, when the two are not aligned; null for the last. */
  pos2: number | null;
  /** The parts switched off, as `ablation.ts` writes them; null for none. */
  off: string | null;
  /** What replaces them: "mean" for their average; null for zeros, the default. */
  mode: "mean" | null;
  /** What Surprise scores: a validation or training sample, the prompt, or a text of one's own (`stext`); null for the default. */
  ssrc: SurpriseSource | null;
  stext: string | null;
  /** The checkpoint Surprise compares with, as `<run>:<step>`; null for none. */
  scmp: string | null;
  /** The layer (from 0) and neuron the Neurons panel has open; null for its defaults. */
  nlayer: number | null;
  neuron: number | null;
}

export const SURPRISE_SOURCES = ["validation", "training", "prompt", "own", "history"] as const;
export type SurpriseSource = (typeof SURPRISE_SOURCES)[number];

/** `run:step` as its parts; null unless it is an id, a colon and a whole number. */
export function parseCheckpoint(value: string | null): { runId: string; step: number } | null {
  const match = value?.match(/^([^:]+):(\d+)$/);
  return match ? { runId: match[1] as string, step: Number(match[2]) } : null;
}

function whole(value: string | null): number | null {
  if (value === null || !/^\d+$/.test(value)) return null;
  return Number(value);
}

/** `1,2,3` as `[1, 2, 3]`; null unless it is whole numbers separated by commas. */
function idList(value: string | null): number[] | null {
  if (value === null || !/^\d+(,\d+)*$/.test(value)) return null;
  return value.split(",").map(Number);
}

export function readParams(search: URLSearchParams): ExploreParams {
  const panel = search.get("panel");
  const text = search.get("text");
  return {
    run: search.get("run") || null,
    step: whole(search.get("step")),
    text: text === null || text === "" ? null : text,
    ids: idList(search.get("ids")),
    pos: whole(search.get("pos")),
    panel: SECTIONS.includes(panel as Section) ? (panel as Section) : null,
    run2: search.get("run2") || null,
    step2: whole(search.get("step2")),
    pos2: whole(search.get("pos2")),
    off: search.get("off") || null,
    mode: search.get("mode") === "mean" ? "mean" : null,
    ssrc: SURPRISE_SOURCES.includes(search.get("ssrc") as SurpriseSource) ? (search.get("ssrc") as SurpriseSource) : null,
    stext: search.get("stext") || null,
    scmp: parseCheckpoint(search.get("scmp")) ? search.get("scmp") : null,
    nlayer: whole(search.get("nlayer")),
    neuron: whole(search.get("neuron")),
  };
}

/** `current` with `changes` made: a value sets the parameter, null removes it. */
export function writeParams(current: URLSearchParams, changes: Partial<ExploreParams>): URLSearchParams {
  const next = new URLSearchParams(current);
  for (const [name, value] of Object.entries(changes)) {
    if (value === null || value === undefined) next.delete(name);
    else next.set(name, String(value));
  }
  return next;
}

/** Saved weights in step order. Older runs exposed only their checkpoints. */
export function savedSteps(run: RunInfo): number[] {
  return run.steps_available ?? run.checkpoints;
}

/** The run asked for, else the newest run with saved weights on an available disk. */
export function chooseRun(runs: RunInfo[], id: string | null): RunInfo | undefined {
  if (id !== null) return runs.find((run) => run.id === id);
  return runs.find((run) => savedSteps(run).length > 0 && !(run.archived && run.archive_connected === false))
    ?? runs.find((run) => savedSteps(run).length > 0);
}

/** The saved step asked for, else the latest checkpoint or snapshot. */
export function chooseStep(run: RunInfo, step: number | null): number | null {
  return step ?? savedSteps(run).at(-1) ?? null;
}

const PROMPT_WORDS = 6;

/**
 * A prompt to start from, so the page is never blank: the run's sample prompt if it
 * has words in it, else the first few words of the training text (`preview`), whose
 * characters the tokeniser is sure to know, else one word.
 */
export function defaultPrompt(run: RunInfo, preview: string | undefined): string {
  const sample = run.config.sample_prompt;
  if (typeof sample === "string" && sample.trim() !== "") return sample;
  const line = preview?.split("\n").find((text) => text.trim() !== "");
  if (line) return line.trim().split(/\s+/).slice(0, PROMPT_WORDS).join(" ");
  return "The";
}
