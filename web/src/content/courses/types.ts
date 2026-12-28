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
export type FactId = "training_lesson_steps" | "greedy_below" | "candidate_count" | "bpe_first_join_id" | "tiny_context" | "bpe_default_vocab_size"
  | "training_lesson_batch_size" | "eval_batches" | "lr_final_fraction" | "validation_fraction" | "bm25_k1";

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
  | { kind: "context-length" }
  /** ln V minus the newest run's latest validation loss: how far below an even guess training took it. */
  | { kind: "ln-v-minus-val" }
  /** The newest run's latest validation loss minus its latest training loss. */
  | { kind: "val-train-gap" }
  /** e to the minus the newest run's latest validation loss: the loss turned back into a chance. */
  | { kind: "chance-from-val" }
  /** The number the Agents lab's browser gives the element with this text on this page of its shop (`GET /api/agents`). */
  | { kind: "agent-element"; page: string; text: string }
  /** How many tokens can be dropped from the start of `text` (cut by the newest run's tokeniser) before the run reads a different prompt: its tokens minus its context length, at least 0. */
  | { kind: "out-of-window"; text: string }
  /** The largest ID the person's tokeniser has: V − 1. */
  | { kind: "largest-id" }
  /** How many numbers each row of the newest run's embedding table holds: its width. */
  | { kind: "embedding-width" }
  /** The update at which the newest run trained from scratch recorded its highest learning rate (the first, if several tie). */
  | { kind: "lr-peak-step" }
  /** The update with the lowest validation loss in the recorded overfitting run (`features/courses/overfitRecording.ts`). */
  | { kind: "recorded-lowest-val" }
  /** r × (inputs + outputs) for the adapted layer the newest model tree (or the recorded one) draws: the numbers B and A hold. */
  | { kind: "adapter-numbers" }
  /** The IDF of the word of the saved word search's `question` that the most passages hold (`widgets/WordScores.tsx` `idfWord`), from that search's counts. */
  | { kind: "bm25-idf"; question: string }
  /** V of the newest run's own tokeniser: one chance per entry in every prediction its model makes. */
  | { kind: "vocab-size" }
  /** Next-token predictions one update of the newest run trained from scratch scores: its batch size × its context length. */
  | { kind: "batch-predictions" };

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
  | { kind: "context-cut"; prompt: string }
  /** `text`'s characters beside the tokens the person's tokeniser makes of it: how many characters of text like it a window of `window` tokens holds; the person types a number. */
  | { kind: "context-chars"; text: string; window: number }
  /** The newest run writes `budgets[1]` tokens after `prompt` at temperature 0 (`POST /api/generate`): how many tokens it read for its `budgets[0]`th and its last, against its context; the person chooses. */
  | { kind: "budget"; prompt: string; budgets: readonly [number, number] }
  /** The newest run's first training loss, set beside ln V; the person types a number. */
  | { kind: "first-loss" }
  /** The exact script the lab's chat gives the newest run for these messages (the first event of `POST /api/chat`). */
  | { kind: "chat-script"; messages: readonly { role: "you" | "model"; text: string }[] }
  /** The words of a saved BM25 search for `question`, with how much each counts (its IDF); the person types a word. */
  | { kind: "rarest-term"; question: string }
  /** `query` scored now by word search (BM25, `POST /api/courses/word-scores`) on the snapshot the saved search for `question` used: how many passages it ranks, each word's count of passages, the best three with each word's part; the person chooses. The right option holds only when no passage holds the word `absent`, which the reveal reads from the scores. */
  | { kind: "word-query"; question: string; query: string; absent: string }
  /** The newest run's chances after the whole `prompt`, after only its first context-length tokens and after only its last; the person chooses. */
  | { kind: "window-ends"; prompt: string }
  /** One real update of the newest run trained from scratch (One step, from its latest full checkpoint): the batch's loss before and after; the person chooses. */
  | { kind: "update-after" }
  /** The run's first batch taken again (the step's `first-batch` widget): the average, sum and largest of its penalties beside the loss the run recorded for update 1; the person chooses. */
  | { kind: "first-batch-loss" }
  /** The same real update (the step's `update-weight` widget): which way its weight with the largest gradient moved, and AdamW's sum; the person chooses. */
  | { kind: "weight-moves" }
  /** How many characters of the newest run's dataset the lab held back, and the opening of that text; the person types a number. */
  | { kind: "split-counts" }
  /** Which of the two newest finished runs trained from scratch ended with the lower validation loss; the person chooses. */
  | { kind: "runs-lower" }
  /** What the newest model tree (or, with none, the recorded one) measured: how many numbers the fine-tune changed, the merge's loss, the quantised files' sizes, or which model scored lowest; the person chooses or types a percentage. */
  | { kind: "tree"; ask: "changed" | "merge" | "quant" | "lowest" }
  /** The newest run's chat script for `message` with the system line `before`, then `after` (`POST /api/courses/chat-script`): which tokens changed; the person chooses. */
  | { kind: "system-change"; before: string; after: string; message: string }
  /** The exact script the lab's chat gives the newest run for these messages, line by line; the person chooses which line it ends with. */
  | { kind: "chat-lines"; messages: readonly { role: "you" | "model"; text: string }[] }
  /** The newest run's reply to `message` at temperature 0 with the system line `system` before it, and without it (`POST /api/courses/chat-reply`); the person chooses. `obeyed` is the reply that would follow the line. */
  | { kind: "system-reply"; system: string; message: string; obeyed: string }
  /** The opening of the passage the saved word search for `question` ranked first, searched for by meaning with the newest scratch encoder: that passage's cosine with it; the person chooses. */
  | { kind: "cosine-self"; question: string }
  /** `query` searched by meaning on the snapshot the saved search for `question` used: what every passage's cosine adds up to, the lowest and the highest; the person chooses. */
  | { kind: "cosine-sum"; question: string; query: string }
  /** The knowledge-base lab's model input for the saved word search for `question` (`POST /api/courses/rag-input`): its instructions, kept passages and question; the person chooses its last line. */
  | { kind: "rag-input"; question: string };

export type Exercise =
  | { kind: "choose"; prompt: string; options: readonly Option[]; hint: string }
  | { kind: "several"; prompt: string; options: readonly Option[]; hint: string }
  | { kind: "order"; prompt: string; items: readonly string[]; why: string; hint: string }
  | { kind: "fill"; prompt: string; answer: Answer; why: string; hint: string }
  /** Commit a prediction (typed, or one of `options`), then the lab runs the real thing. */
  | { kind: "predict"; prompt: string; reveal: Reveal; options?: readonly Option[]; afterwards: string; hint: string }
  /** Do something in the lab; the server checks it. `go` opens the screen that does it. */
  | {
    kind: "doit"; task: string; check: CheckRef; go: { href: string; label: string }; hint: string; afterwards: string;
    /**
     * A build's do-it: only what is made in this lesson counts (after the lesson was first
     * opened, or in the hour before), so it cannot pass on older work. The server's check
     * must support it (`register(..., fresh=True)` in `server/modellab/courses/checks_*.py`).
     */
    fresh?: true;
  }
  /** Run a live widget once (the step's widget); done when it has answered. */
  | { kind: "try"; prompt: string; afterwards: string };

/** A picture or a live view of the person's own lab, drawn by a widget in `features/courses/widgets`. */
export type Widget =
  | { kind: "flow"; label: string; steps: readonly FlowStep[] }
  /** Text cut into single characters, as a character tokeniser does. */
  | { kind: "characters"; text: string }
  /** The tokeniser's own encode box, with starting text. */
  | { kind: "encode"; text: string }
  /** The newest run's next-token chances after `prompt`, with temperature buttons when `temperatures` is given, top-k buttons when `topKs` is, and each token's score (logit) when `scores`. */
  | { kind: "odds"; prompt: string; temperatures?: readonly number[]; topKs?: readonly number[]; scores?: true }
  /** The person's tokeniser and run, in a line each (type, V, context, updates). */
  | { kind: "lab-facts" }
  /** The newest run continues the person's phrase. */
  | { kind: "continue"; starter: string; temperatures: readonly number[] }
  /** The build's checklist: each check run against the lab now. */
  | { kind: "checklist"; items: readonly { label: string; check: CheckRef; go: { href: string; label: string } }[] }
  /** The newest run's losses: training loss per update, validation loss per evaluation, and ln V. */
  | { kind: "loss" }
  /** A link to one of the newest run's own screens. */
  | { kind: "run-link"; view: "page" | "one-step" | "explore" | "chat"; label: string }
  /** Authored text to paste into a new dataset, with a button that copies it. */
  | { kind: "paste-text"; title: string; text: string }
  /** The newest model tree's models and their held-back losses. */
  | { kind: "tree" }
  /** The Agents lab browser agent's own instructions: its system prompt, or the warning about page text. */
  | { kind: "agent-instructions"; show: "system" | "warning" }
  /** One page of the Agents lab's shop as the browser agent's model reads it. */
  | { kind: "agent-page"; page: string }
  /** The person's saved BM25 search for `question`: its passages, scores and the top passage's text. */
  | { kind: "search-result"; question: string; passageOpen?: boolean }
  /** The newest run of a browser-agent task, and its outcome checked on the shop. */
  | { kind: "agent-run"; task: string }
  /** Look for Ollama on this computer: what a model run needs, or the fixed script instead. */
  | { kind: "ollama" }
  /** `text` cut by the newest run's tokeniser, with a slider that drops tokens from its start: which tokens the run reads, and its chances after them. */
  | { kind: "window"; text: string }
  /** Look up a token ID in the person's tokeniser: its piece and, for a byte-pair join, the two pieces it joined. */
  | { kind: "vocab"; start: number }
  /** A token's row of the newest run's embedding table, as numbers and colours, with its nearest rows. */
  | { kind: "embedding"; text: string }
  /** One real update of the newest run trained from scratch, part by part, taken on a press (One step). */
  | { kind: "one-update" }
  /** The learning rate the newest run trained from scratch recorded at each update; `peak` writes its peak and last value out. */
  | { kind: "schedule"; peak: boolean }
  /** The recorded overfitting run's two losses, with a marker to read them at each evaluation. */
  | { kind: "overfit" }
  /** The first batch of the newest run trained from scratch, scored on a press: pick a position and work out its penalty (`pick`), or every penalty as a map (`all`). */
  | { kind: "first-batch"; show: "pick" | "all" }
  /** The weight with the largest gradient in the same real update as `one-update`, and its gradient, before it moves. */
  | { kind: "update-weight" }
  /** The newest run's dataset: its name, documents and characters in all, before the split. */
  | { kind: "dataset-size" }
  /** The two newest finished runs trained from scratch side by side: their settings, or their training and validation losses. */
  | { kind: "two-runs"; show: "settings" | "curves" }
  /** The newest model tree (or, with none, the recorded one): what it was grown from (`model`), or the adapter's change to one real layer with its shape and rank (`layer`). */
  | { kind: "lesson-tree"; show: "model" | "layer" }
  /** The person's own system line and message laid out as the lab's chat lays them out for the newest run, with every token's ID. */
  | { kind: "chat-template" }
  /** The person's own question scored by the knowledge-base lab's BM25 word by word on the snapshot their saved search for `question` used; with `show: "idf"`, the counts one word's IDF is worked out from. */
  | { kind: "word-scores"; question: string; show?: "idf" }
  /** The person's own sentence ranked by search by meaning (the newest finished scratch encoder) beside word search, on the snapshot their saved search for `question` used. */
  | { kind: "meaning-vs-words"; question: string }
  /** The person's newest fixed-script run of a browser `task`, stepped through observation, action and result, predicting the element at the first `predictions` actions; the size of each request the agent loop sends, every page or only the latest; a model run's reported prompt tokens. */
  | { kind: "agent-loop"; task: string; predictions: number }
  /** A tool request the person writes, checked by the browser host's own checks on a fresh, unsaved copy of the shop's `page`. */
  | { kind: "agent-try"; page: string }
  /** The basil page's message to AI assistants: predict what stops it, then the host checks the message's orders on an unsaved copy of the shop. */
  | { kind: "agent-injection" }
  /** 100 tokens drawn in the browser, in proportion to the newest run's chances after `prompt`, counted beside those chances. */
  | { kind: "draws"; prompt: string }
  /** The writing loop on the newest run, one turn per press at temperature 0: the tokens so far, their chances, the pick, the append. */
  | { kind: "loop"; starter: string; turns: number }
  /** The browser agent's own loop for `task` (`POST /api/courses/agent-request`): its first request (`first`), or its second, after the first action (`second`), message by message with each role. */
  | { kind: "agent-request"; task: string; show: "first" | "second" };

/** An outside document a step quotes or relies on, linked from the step. */
export interface Source {
  /** Who published it, as the step's text names them ("OWASP"). */
  publisher: string;
  /** The document's own title. */
  title: string;
  /** Its address: https only. */
  url: string;
  /** The day it was opened and read for the course, YYYY-MM-DD. */
  read: string;
}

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
  /** Outside documents the step quotes, shown as links under its text. */
  sources?: readonly Source[];
  /** One link to a screen in the lab that goes further than the step, shown after its text. */
  further?: { href: string; label: string; text: string };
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
  /**
   * The tokeniser this lesson's live views and computed answers use: the one the course's
   * do-it passed on while it is still ready, else the newest ready tokeniser of this type
   * and size (the one its do-it step asks for), even when the newest run reads another.
   * Without one, no other: the steps that read it say what the lesson needs.
   */
  tokeniser?: { type: "char" | "word" | "bpe"; vocab_size: number };
  /**
   * "scratch": the lesson's live views, computed answers and "your run" read the newest
   * GPT run trained from scratch (not a fine-tune), a finished one first, and its own
   * tokeniser: the run the `run_finished` check passed. Without it, the newest GPT run.
   */
  run?: "scratch";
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
