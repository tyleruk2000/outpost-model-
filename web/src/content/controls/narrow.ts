/**
 * A narrow model for a search box (`/narrow`, lab-6t3 phase 4): the baselines on development
 * cases, a run's settings, Start and Stop, scoring on development and the one read of the
 * authored test, and asking a trained run to correct a word.
 *
 * Written from `server/modellab/narrow/routes.py`, `jobs.py`, `experiment.py`, `train.py`,
 * `answer.py`, `scoring.py` and `web/src/features/narrow/`.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const DEV = "docs/superpowers/specs/2026-12-28-narrow-model-for-outpost-design.md; server/tests/fixtures/narrow/development.json";

export const narrowControls = {
  "narrow.baselines.score": {
    kind: "action",
    label: "Score the baselines",
    does: "Runs the rule and the counted model on the 444 development cases on this computer and shows their rates. No model is trained and the authored test is not read.",
    undo: "Nothing to undo: it changes nothing.",
    connectsOut: false,
    source: "server/modellab/narrow/routes.py baselines; server/modellab/narrow/jobs.py NarrowLab.baselines",
  },
  "narrow.train.candidate": {
    kind: "setting",
    label: "Setting",
    short: "The GPT's updates and batch, from the candidates compared on the development cases before the test was read.",
    choices: [["A candidate", "Tiny with 2,000, 4,000 or 8,000 updates, or 8,000 with batches of 64 lines."]],
    defaultValue: "The frozen candidate",
    defaultWhy: "Chosen by the highest median over seeds 0, 1 and 2 of development cases right with the answer held to the list (server/modellab/narrow/experiment.py CHOOSING_RULE), then frozen before the one read.",
    range: "The four candidates listed.",
    term: "Narrow model",
    measured: { recorded: "Development cases right of 444, held to the list, seeds 0, 1, 2: tiny-2000 251, 253, 264; tiny-4000 226, 234, 251; tiny-8000 219, 201, 203.", where: DEV },
    source: "server/modellab/narrow/experiment.py CANDIDATES, CHOOSING_RULE; server/modellab/narrow/jobs.py NarrowLab.start",
  },
  "narrow.train.steps": {
    kind: "setting",
    label: "Updates",
    short: "How many updates each seed trains for: each update draws a batch of training lines and moves the weights once.",
    up: "More time; on the development cases more updates did not give more right answers.",
    down: "Less time and a less trained model.",
    defaultValue: "The candidate's own",
    defaultWhy: NO_REASON,
    range: "A whole number from 1 to 8,000; a seed is stopped at its time limit.",
    term: null,
    noTermReason: "Updates are the lab's word for optimiser steps.",
    measured: { recorded: "tiny-2000 took 74 to 127 s a seed, tiny-4000 176 to 301 s and tiny-8000 155 to 309 s, at load averages 15 to 50 on 12 cores, checks included.", where: DEV },
    source: "server/modellab/narrow/train.py MAX_STEPS, MAX_SECONDS; server/modellab/narrow/jobs.py NarrowLab.start",
  },
  "narrow.train.seeds": {
    kind: "setting",
    label: "Seeds",
    short: "How many seeds of the GPT are trained on each split: seeds 0, 1 and so on.",
    up: "More seeds show more of how much one setting varies; the pass rule needs all three.",
    down: "Fewer seeds; a run with fewer than three gets no verdict from the pass rule.",
    defaultValue: "3",
    defaultWhy: "The pass rule asks for the same verdict at seeds 0, 1 and 2 (server/modellab/narrow/experiment.py PASS_RULE).",
    range: "A whole number from 1 to 3.",
    term: "Seed",
    measured: { recorded: "On the development cases, the three seeds of tiny-2000 were right on 251, 253 and 264 of 444.", where: DEV },
    source: "server/modellab/narrow/jobs.py MAX_SEEDS",
  },
  "narrow.train.splits": {
    kind: "setting",
    label: "Splits",
    short: "Which training lines the GPT learns from: lines made from the training words only, from every word, or both.",
    choices: [["New words and known words", "Two models a seed, one on each split."], ["New words", "Only lines from the training words; no test word is seen."], ["Known words", "Lines from every word, with any line one edit from a test or development slip removed."]],
    defaultValue: "New words and known words",
    defaultWhy: "Both, so a read can show what seeing the test words as words (never their slips) changes; the one read is made with both (server/modellab/narrow/jobs.py NarrowLab.read_test).",
    range: "One of the three.",
    term: "Held-out cases",
    notMeasured: "A choice of data, not an amount.",
    source: "server/modellab/narrow/examples.py training_lines, protect; server/modellab/narrow/jobs.py NarrowLab.start",
  },
  "narrow.train.start": {
    kind: "action",
    label: "Train",
    does: "Trains the GPT's seeds one after another on this computer's processor, on the chosen split's lines, and checks it on the development cases every 250 updates. Nothing leaves this computer.",
    undo: "Stop it; delete the run in Storage.",
    connectsOut: false,
    source: "server/modellab/narrow/routes.py start; server/modellab/narrow/jobs.py NarrowLab.start",
  },
  "narrow.train.stop": {
    kind: "action",
    label: "Stop",
    does: "Stops between updates; seeds already finished are kept and the seed in progress is kept as stopped, not as trained.",
    undo: "Train a new run.",
    connectsOut: false,
    source: "server/modellab/narrow/routes.py stop; server/modellab/narrow/jobs.py NarrowLab.stop",
  },
  "narrow.score.dev": {
    kind: "action",
    label: "Score on development",
    does: "Scores every arm of this run on the 444 development cases: the rule, the counted model and the GPT held to the list and free. The authored test is not read.",
    undo: "Nothing to undo: a later score replaces the one shown.",
    connectsOut: false,
    source: "server/modellab/narrow/routes.py score; server/modellab/narrow/jobs.py NarrowLab.score",
  },
  "narrow.score.reason": {
    kind: "setting",
    label: "Why read the test again",
    short: "The reason for a second read of the authored test, kept beside the first; without one a second read is refused.",
    choices: [["Your words", "Up to 1,000 characters."]],
    defaultValue: "Empty",
    defaultWhy: NO_REASON,
    range: "1 to 1,000 characters.",
    term: "Test set",
    notMeasured: "Text, not an amount.",
    source: "server/modellab/narrow/routes.py Score; server/modellab/narrow/jobs.py NarrowLab.read_test",
  },
  "narrow.score.test": {
    kind: "action",
    label: "Read the authored test",
    does: "Reads the authored test once and scores every arm of this run on it. Each item's read is counted before any figure is worked out; it is refused until a setting has been frozen.",
    undo: "A read cannot be taken back; the count stays when the run is deleted.",
    connectsOut: false,
    source: "server/modellab/narrow/routes.py score; server/modellab/narrow/jobs.py NarrowLab.read_test",
  },
  "narrow.read.word": {
    kind: "setting",
    label: "A typed word",
    short: "One word to correct, as a person might type it in the search box.",
    choices: [["Your word", "One word of letters, up to 32 characters, read in lower case."]],
    defaultValue: "vattery",
    defaultWhy: "One of the slips Outpost's own tests name, as this repository records them (server/modellab/narrow/scoring.py OUTPOST_SLIPS).",
    range: "1 to 32 characters.",
    term: "Edit distance",
    notMeasured: "Text, not an amount.",
    source: "server/modellab/narrow/routes.py Typed; server/modellab/narrow/jobs.py NarrowLab.answer",
  },
  "narrow.read.answer": {
    kind: "action",
    label: "Correct it",
    does: "Asks every arm of this run what it would offer for the word, and shows the three words the beam kept with their summed log-probabilities. The word is not stored.",
    undo: "Nothing to undo: it changes nothing.",
    connectsOut: false,
    source: "server/modellab/narrow/routes.py answer; server/modellab/narrow/jobs.py NarrowLab.answer; server/modellab/narrow/answer.py held",
  },
} satisfies Record<string, ControlExplanation>;
