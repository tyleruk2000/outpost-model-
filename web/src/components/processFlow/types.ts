/**
 * The data a process flow draws (docs/superpowers/specs/2026-12-28-flow-diagrams-design.md,
 * "The data shape"). A screen's adapter, a pure function in its own feature folder, turns
 * its API record into a `FlowRecord`; the component fetches nothing and computes no figure.
 */

/**
 * What happened at one step. Never shown by colour alone: each has a word and a mark.
 * skipped: the code reached it and chose not to run it ("the cache is off");
 * not_reached: the run ended before it.
 */
export type StepState = "not_started" | "running" | "done" | "failed" | "skipped" | "not_reached" | "waiting" | "stopped";

export const STEP_STATES: readonly StepState[] = ["not_started", "running", "done", "failed", "skipped", "not_reached", "waiting", "stopped"];

/** A number (or a shape) the record holds, or one worked out from what it holds. */
export interface Figure {
  /** "time", "tokens read", "permits left", "new keys". */
  label: string;
  /** null shows "not recorded", never 0. */
  value: number | null;
  /** Instead of a number, a shape the record holds: "(1, 4, 1, 16)". */
  text?: string;
  /**
   * "share" is a fraction of a whole (0.25), shown as a percentage; "score" a signed number
   * with no unit of its own, such as a logit or a difference of two (shown "+8.92", "−8.87").
   */
  unit: "ms" | "s" | "tokens" | "bytes" | "count" | "permits" | "share" | "score";
  /**
   * measured: by the lab's own clock or count; reported: by another program (named in the
   * label, such as "tokens read, Ollama's count"); worked_out: from other figures, said
   * beside it; planned: a plan's figure before the run.
   */
  basis: "measured" | "reported" | "worked_out" | "planned";
}

export type NodeKind = "model" | "code" | "check" | "tool" | "person" | "data" | "end";

export interface FlowNode {
  id: string;
  /** The step's own name, as the record or the server's list gives it. */
  label: string;
  /** Shown as a word, not a colour. */
  kind: NodeKind;
  state: StepState;
  /** The record's own word when it says more: "Replayed from the journal", "429, retry after 7 s". */
  stateNote?: string;
  /** At most 3 on the box; all of them in the detail and the table. */
  figures?: Figure[];
  /** At most 2 words always on the box: "untrusted", "recomputed". */
  tags?: string[];
  /**
   * Short words shown on the box and in their own column of the table ("trusted", "holds
   * planted text"), so a meaning a lesson marks is never carried by colour alone.
   */
  marks?: string[];
  /** At most one node per flow: a word and a thick patterned outline, apart from selection. */
  highlight?: string;
  /** Its outgoing edges: all of them run, or one is chosen. */
  fanOut?: "all" | "one";
  /** A folded loop's step: how many times it ran. */
  rounds?: number;
  /**
   * What follows a step drawn with no arrow out of it, in words, in place of "The run ended
   * here": a folded loop's side step, after which the loop carries on.
   */
  after?: string;
}

export interface FlowEdge {
  from: string;
  to: string;
  /** Why it was taken: "miss", "not approved". */
  label?: string;
  /** What it carried: one figure, on the drawing and in the table. */
  figure?: Figure;
  /** null before a run. */
  taken: boolean | null;
  /** Goes back to an earlier step (a folded loop); a cycle without it is refused. */
  back?: true;
  /** How many times a folded loop went back. */
  times?: number;
}

export interface FlowRecord {
  /**
   * live: a run still going, read again by the screen; recorded: a finished run's record;
   * plan: before any run, the steps the code will run; example: a fixed worked example whose
   * numbers the lab's code computed, with a test that recomputes them.
   */
  mode: "live" | "recorded" | "plan" | "example";
  /** Required, shown under the caption: which record, or which code, the boxes come from. */
  source: string;
  nodes: FlowNode[];
  edges: FlowEdge[];
  /** The whole run's figures, shown once under the drawing. */
  total?: Figure[];
  /** The record's load note, shown beside the total. */
  note?: string;
}

/** One of two or three flows of the same task drawn beside each other. */
export interface FlowLane {
  title: string;
  record: FlowRecord;
}

/** An arrow between lanes, by lane index (0 is the first) and node id. */
export interface FlowAcross {
  fromLane: number;
  from: string;
  toLane: number;
  to: string;
  label: string;
}

/** Drawn per lane: a larger lane is shown as a table only. */
export const LIMITS = { nodes: 40, edges: 60, figuresOnBox: 3, tagsOnBox: 2 } as const;
