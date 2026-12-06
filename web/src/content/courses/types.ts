/**
 * The shape of a course: course → sections → lessons → steps. A step is one idea on one
 * screen: a sentence or two, an optional picture or live widget, and usually one
 * exercise. Content files (`writes.ts`, `learns.ts`, `assistant.ts`) are checked by
 * `courses.test.ts`, which also writes the server's copy of the ids
 * (`server/modellab/courses/manifest.json`).
 */
import type { FlowStep } from "../../components/LearningFlow";

/** A word as it appears in the step's text, and the glossary entry it links to at first use. */
export type Terms = readonly (readonly [word: string, term: string])[];

/** One option of a choose or several exercise, with the reason it is right or wrong. */
export interface Option {
  text: string;
  right: boolean;
  /** Shown when this option is chosen (or, in several, when it is misjudged): why. */
  why: string;
}

/**
 * Numbers an authored answer relies on, named for the code constant they come from;
 * `server/tests/test_courses.py` compares each with the code.
 */
export type FactId = "training_lesson_steps" | "greedy_below" | "candidate_count" | "bpe_first_join_id" | "tiny_context" | "bpe_default_vocab_size";

/** What the lab works out at run time for a computed answer or a reveal. */
export type Compute =
  /** How many tokens the person's tokeniser makes of `text`. */
  | { kind: "token-count"; text: string }
  /** The ID the person's tokeniser gives `text` (one token). */
  | { kind: "token-id"; text: string }
  /** ln V for the person's tokeniser. */
  | { kind: "ln-v" }
  /** 1 / V for the person's tokeniser. */
  | { kind: "uniform" }
  /** The context length of the person's newest run. */
  | { kind: "context-length" };

export type Answer =
  | { kind: "number"; value: number; tolerance: number; unit?: string; fact?: FactId }
  | { kind: "word"; accept: readonly string[] }
  | { kind: "computed"; compute: Compute; tolerance: number; unit?: string };

/** A task in the lab, checked by the server (`server/modellab/courses/checks.py`). */
export interface CheckRef {
  name: string;
  params: Record<string, string | number | boolean>;
}

/** What the person's prediction is compared with once it is committed. */
export type Reveal =
  /** The newest run's next-token chances after `prompt`; the person types their guess. */
  | { kind: "next-token"; prompt: string }
  /** The top token's chance at temperature 1 and at `temperature`; the person chooses. */
  | { kind: "temperature"; prompt: string; temperature: number }
  /** How many tokens the person's tokeniser makes of `text`; the person types a number. */
  | { kind: "token-count"; text: string }
  /** The prompt cut to the newest run's context: how many tokens are kept. */
  | { kind: "context-cut"; prompt: string };

export type Exercise =
  | { kind: "choose"; prompt: string; options: readonly Option[]; hint: string }
  | { kind: "several"; prompt: string; options: readonly Option[]; hint: string }
  | { kind: "order"; prompt: string; items: readonly string[]; why: string; hint: string }
  | { kind: "fill"; prompt: string; answer: Answer; why: string; hint: string }
  /** Commit a prediction (typed, or one of `options`), then the lab runs the real thing. */
  | { kind: "predict"; prompt: string; reveal: Reveal; options?: readonly Option[]; afterwards: string; hint: string }
  /** Do something in the lab; the server checks it. `go` opens the screen that does it. */
  | { kind: "doit"; task: string; check: CheckRef; go: { href: string; label: string }; hint: string; afterwards: string }
  /** Run a live widget once (the step's widget); done when it has answered. */
  | { kind: "try"; prompt: string; afterwards: string };

/** A picture or a live view of the person's own lab, drawn by a widget in `features/courses/widgets`. */
export type Widget =
  | { kind: "flow"; label: string; steps: readonly FlowStep[] }
  /** Text cut into single characters, as a character tokeniser does. */
  | { kind: "characters"; text: string }
  /** The tokeniser's own encode box, with starting text. */
  | { kind: "encode"; text: string }
  /** The newest run's next-token chances after `prompt`, with temperature buttons when `temperatures` is given. */
  | { kind: "odds"; prompt: string; temperatures?: readonly number[] }
  /** The person's tokeniser and run, in a line each (type, V, context, updates). */
  | { kind: "lab-facts" }
  /** The newest run continues the person's phrase. */
  | { kind: "continue"; starter: string; temperatures: readonly number[] }
  /** The build's checklist: each check run against the lab now. */
  | { kind: "checklist"; items: readonly { label: string; check: CheckRef; go: { href: string; label: string } }[] };

export interface Step {
  id: string;
  title: string;
  /** One to three short paragraphs. */
  text: readonly string[];
  terms?: Terms;
  widget?: Widget;
  exercise?: Exercise;
  /** Numbers from the code that this step's text states (`facts.ts`). */
  facts?: readonly FactId[];
}

export interface Lesson {
  id: string;
  title: string;
  /** One line: what the lesson is about. */
  summary: string;
  minutes: number;
  build?: true;
  /** What the lesson makes in the lab, if anything ("a dataset and a tokeniser"). */
  makes?: string;
  /** The Learning path lesson (`/learn?lesson=<id>`) that explains the same ideas. */
  learningPath?: string;
  steps: readonly Step[];
}

export interface Section {
  id: string;
  title: string;
  lessons: readonly Lesson[];
}

export interface Course {
  id: string;
  title: string;
  summary: string;
  sections: readonly Section[];
  /** The build's "what you can now explain" list. */
  canExplain: readonly string[];
}

/** What a step asks for, as the server records it. */
export type StepKind = "read" | Exercise["kind"];

export function stepKind(step: Step): StepKind {
  return step.exercise?.kind ?? "read";
}

/** Every lesson of a course, in order, with its section. */
export function lessonsOf(course: Course): { lesson: Lesson; section: Section }[] {
  return course.sections.flatMap(section => section.lessons.map(lesson => ({ lesson, section })));
}
