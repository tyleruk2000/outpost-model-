/**
 * Learn the notes or look them up (`/knowledge/learn-or-look-up`).
 *
 * Written from the screen in `web/src/features/learnLookup/` and the server in
 * `server/modellab/learn_lookup/` (notes and questions in `lesson.json` and
 * `lesson.py`, training and answering in `arms.py`, runs and saving in `runs.py`).
 * Nothing here is a measurement: the screen shows each person's own runs.
 */

import type { ControlExplanation } from "./types";

export const learnLookupControls = {
  "learnLookup.run.start": {
    kind: "action",
    label: "Run the comparison",
    does: "Trains three small GPTs on this computer's processor with seed 0 (a base on the lab's practice text, one from scratch on snapshot 1, a copy of the base on snapshot 1), asks all seven questions of four arms, retrains a copy of the base on snapshot 2 and asks again, then saves one record. No model files are kept.",
    undo: "The saved record stays and is listed under Results. Delete it on Storage, which previews what goes; a data reset also removes it with the other knowledge-base records.",
    connectsOut: false,
    source: "web/src/features/learnLookup/LearnLookupLesson.tsx; server/modellab/learn_lookup/runs.py compare",
  },
  "learnLookup.run.repeat": {
    kind: "action",
    label: "Repeat with another seed",
    does: "Runs the same comparison again with the next seed after the highest one saved. The seed draws each model's first random weights and the stretches of text each training update reads; the practice text, notes, questions and settings stay the same. Saves one more record, shown in the table of saved comparisons.",
    undo: "The new record stays beside the others. Delete it on Storage, which previews what goes.",
    connectsOut: false,
    source: "web/src/features/learnLookup/LearnLookupLesson.tsx; server/modellab/learn_lookup/routes.py start; server/modellab/learn_lookup/runs.py LearnLookupRuns.start",
  },
  "learnLookup.run.stop": {
    kind: "action",
    label: "Stop the comparison",
    does: "Asks the run in progress to stop at its next training update or answer; everything it trained or answered is discarded and nothing is saved.",
    undo: "Cannot be resumed. Run the comparison again.",
    connectsOut: false,
    source: "web/src/features/learnLookup/LearnLookupLesson.tsx LiveJob; server/modellab/learn_lookup/runs.py LearnLookupRuns.stop",
  },
  "learnLookup.saved.choose": {
    kind: "setting",
    label: "Saved comparison",
    short: "Chooses which saved comparison record the results, diagrams and costs on this page are read from; it reads the record only and trains nothing.",
    choices: [["A saved comparison", "Every table and number on the page comes from that record, by the date it was saved."]],
    defaultValue: "The newest saved comparison",
    defaultWhy: "The code records no reason for this default. Observed, not a reason: the server lists saved records newest first (server/modellab/learn_lookup/runs.py saved_runs) and the screen shows the first.",
    range: "The newest 50 saved records that pass their digest check; a damaged record is left out of the list.",
    term: null,
    noTermReason: "The lab's own saved records, not a named setting elsewhere.",
    notMeasured: "A choice of record, not an amount.",
    source: "web/src/features/learnLookup/LearnLookupLesson.tsx; server/modellab/learn_lookup/runs.py saved_runs",
  },
  "learnLookup.qwen.start": {
    kind: "action",
    label: "Run the Qwen arms",
    does: "Starts one sandboxed child that copies the verified float Qwen3-0.6B files into a job folder and opens them on the processor, then with seed 0 asks all seven questions of the base alone and with the best BM25 note in its input (against both snapshots), trains a LoRA adapter on snapshot 1's notes and asks again, trains a fresh adapter on snapshot 2's notes and asks again, checks the base's weights are unchanged, and saves one record. Refused while another comparison or native model job is running.",
    undo: "The saved record stays and is listed under Qwen results. Delete it on Storage, which previews what goes. The adapters and the job's copy of the model are not kept.",
    connectsOut: false,
    source: "web/src/features/learnLookup/QwenArms.tsx; server/modellab/learn_lookup/runs.py LearnLookupRuns.start_qwen; server/modellab/learn_lookup/qwen.py compare; examples/standard_tools/chat_notes/notes.py Notes",
  },
  "learnLookup.qwen.repeat": {
    kind: "action",
    label: "Repeat the Qwen arms with another seed",
    does: "Runs the Qwen arms again with the next seed after the highest one saved. The seed draws the adapters' first random weights and the order the notes are read in each update; the base, notes, questions and settings stay the same. Saves one more record.",
    undo: "The new record stays beside the others. Delete it on Storage, which previews what goes.",
    connectsOut: false,
    source: "web/src/features/learnLookup/QwenArms.tsx; server/modellab/learn_lookup/routes.py start_qwen",
  },
  "learnLookup.qwen.stop": {
    kind: "action",
    label: "Stop the Qwen arms",
    does: "Asks the Qwen run to stop: the supervisor ends the child at once, even in the middle of an answer or a training run, removes its copy of the model, and nothing is saved.",
    undo: "Cannot be resumed. Run the Qwen arms again.",
    connectsOut: false,
    source: "web/src/features/learnLookup/QwenArms.tsx LiveJob; server/modellab/learn_lookup/runs.py LearnLookupRuns.stop; server/modellab/tuning/chat_process.py NativeWorker",
  },
  "learnLookup.qwen.saved.choose": {
    kind: "setting",
    label: "Saved Qwen run",
    short: "Chooses which saved Qwen record the Qwen tables, costs and exact inputs are read from; it reads the record only and opens no model.",
    choices: [["A saved Qwen run", "Every Qwen table and number comes from that record, by the date it was saved and its seed."]],
    defaultValue: "The newest saved Qwen run",
    defaultWhy: "The code records no reason for this default. Observed, not a reason: the server lists saved records newest first (server/modellab/learn_lookup/runs.py saved_runs) and the screen shows the first.",
    range: "The newest 50 saved Qwen records that pass their digest check; a damaged record is left out of the list.",
    term: null,
    noTermReason: "The lab's own saved records, not a named setting elsewhere.",
    notMeasured: "A choice of record, not an amount.",
    source: "web/src/features/learnLookup/QwenArms.tsx; server/modellab/learn_lookup/runs.py saved_runs",
  },
} as const satisfies Record<string, ControlExplanation>;
