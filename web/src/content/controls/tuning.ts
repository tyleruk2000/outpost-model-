/**
 * Fine-tune a chat model (`/train/chat-tuning`): Qwen3-0.6B adapted with LoRA on the
 * lab's authored answer-only examples.
 *
 * Written from `server/modellab/tuning/chat_lesson_contract.py` (RECIPE: 12 updates,
 * batch 1, at most 128 positions, LoRA rank 8 and alpha 16 on q_proj and v_proj,
 * AdamW at 0.0002 with weight decay 0.01, clipping at 1.0, no scheduler, seed 0,
 * saves at steps 0, 1, 4, 8 and 12), `chat_assets.py` (the local copy and the
 * download) and `chat_run.py` (the training loop, Stop and Continue). No setting of
 * this recipe can be changed on the screen.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const CONTRACT = "server/modellab/tuning/chat_lesson_contract.py RECIPE";
const LIFECYCLE = "web/src/features/runs/queries.ts runAction; server/modellab/tuning/chat_run.py";

export const tuningControls = {
  "tuning.setup.use_local": {
    kind: "action",
    label: "Use a verified local copy",
    does: "Reads the Qwen3-0.6B files from the folder the operator configured (MODELLAB_QWEN3_SOURCE), checks each against its fixed SHA-256 digest, and copies them into the lab's data. The source folder is never changed.",
    undo: "The copy stays in the lab's data; there is no button to remove only it. Settings → Delete lab data removes it with all the lab's other data.",
    connectsOut: false,
    source: "server/modellab/tuning/chat_assets.py use_local, verify_local_bundle, _publish",
  },
  "tuning.setup.download_ack": {
    kind: "setting",
    label: "Allow this fixed model download",
    short: "Permits one download of the pinned Qwen3-0.6B revision from Hugging Face. It clears once the download is queued.",
    choices: [["Ticked", "Download the training model becomes available."], ["Clear", "Nothing can be downloaded from this page."]],
    defaultValue: "Clear",
    defaultWhy: "The server refuses a download request without an explicit acknowledgement (\"explicit acknowledgement required\", server/modellab/tuning/chat_lesson_contract.py DownloadRequest), and the page clears the box after each download.",
    range: "Ticked or clear.",
    term: null,
    noTermReason: "A consent step of this lab, with no wider name.",
    notMeasured: "A permission, not an amount.",
    source: "web/src/features/tuning/ChatTuning.tsx SetupPanel; server/modellab/tuning/chat_assets.py download",
  },
  "tuning.setup.download": {
    kind: "action",
    label: "Download the training model",
    does: "Queues nine files of Qwen/Qwen3-0.6B at one pinned revision in Downloads and tasks, about 1.5 GB in all, each checked against its expected size and SHA-256 digest. It first refuses if there is not enough free disk.",
    undo: "Queued downloads can be cancelled in Downloads and tasks. Files that finished stay until Delete lab data removes them.",
    connectsOut: "huggingface.co, for the files of Qwen/Qwen3-0.6B at the revision the lab pins",
    source: "server/modellab/tuning/chat_assets.py download; server/modellab/tuning/chat_asset_manifest.json",
  },
  "tuning.setup.device": {
    kind: "setting",
    label: "Training device",
    short: "Where the 12 updates will run: the CPU (four threads) or the Mac's graphics processor (MPS). Both use 32-bit floating point.",
    choices: [
      ["CPU", "Four threads; the recipe's own thread count."],
      ["MPS", "The Mac's graphics processor, without falling back to the CPU for unsupported operations."],
    ],
    defaultValue: "CPU",
    defaultWhy: NO_REASON,
    range: "CPU or MPS. A device can start training only after Check training device succeeded for the current model copy, on the macOS 15.6.1 Apple M2 Max setup the check accepts.",
    term: "Device",
    notMeasured: "No time per update is recorded for either device in the repository.",
    source: `${CONTRACT} (cpu_threads, mps_fallback); web/src/features/tuning/chatTuningApi.ts checkedDevice`,
  },
  "tuning.setup.check_device": {
    kind: "action",
    label: "Check training device",
    does: "Runs a small probe on the chosen device to record whether it may queue this lesson. It does not open the model, train or generate.",
    undo: "Nothing to undo: it records only the check's result.",
    connectsOut: false,
    source: "server/modellab/tuning/chat_run_routes.py check_device; server/modellab/tuning/chat_device_probe.py",
  },
  "tuning.setup.prepare": {
    kind: "action",
    label: "Prepare authored examples",
    does: "Uses the model's own tokeniser and chat template to turn the authored examples into token ids with answer-only labels, and saves that preparation. It does not open the model.",
    undo: "Nothing to undo: it changes no model.",
    connectsOut: false,
    source: "server/modellab/tuning/chat_assets.py prepare",
  },
  "tuning.setup.case": {
    kind: "setting",
    label: "Prepared training case",
    short: "Which prepared example the page shows, with its token pieces and labels. It changes what you read, not what is trained: every case is used.",
    choices: [["A case", "In Inspect, shows each token's piece, id and whether its label is scored or masked (−100)."]],
    defaultValue: "The first prepared case",
    defaultWhy: NO_REASON,
    range: "The prepared training cases. A case named in the address but not prepared is kept and marked.",
    term: null,
    noTermReason: "A choice of what to show.",
    notMeasured: "It changes what is shown, not training.",
    source: "web/src/features/tuning/ChatTuning.tsx SetupPanel",
  },
  "tuning.setup.start": {
    kind: "action",
    label: "Start training",
    does: "Saves and queues a run of the fixed recipe on the chosen device: 12 updates of one example each, LoRA of rank 8 and alpha 16 on the query and value projections, AdamW at 0.0002 with clipping at 1.0, seed 0, saves at steps 0, 1, 4, 8 and 12. Then it compares the base and tuned model on held-back cases.",
    undo: "Starting cannot be undone. The run can be stopped, or deleted from Runs. The original model is not changed.",
    connectsOut: false,
    source: `server/modellab/tuning/chat_run_routes.py; ${CONTRACT}`,
  },
  "tuning.setup.stop_waiting": {
    kind: "action",
    label: "Stop waiting",
    does: "Stops this page waiting for its request and discards any result that arrives late. The server may still finish work it had already accepted.",
    undo: "Press the action again; check Downloads and tasks or local readiness first.",
    connectsOut: false,
    source: "web/src/features/tuning/ChatTuning.tsx SetupPanel (cancel)",
  },
  "tuning.run.stop": {
    kind: "action",
    label: "Stop",
    does: "Stops the run at the next completed update. Only steps 0, 1, 4, 8 and 12 are saved, so updates after the last save are lost.",
    undo: "Continue from latest save restores the last save and repeats the lost updates.",
    connectsOut: false,
    source: LIFECYCLE,
  },
  "tuning.run.pause": {
    kind: "action",
    label: "Pause",
    does: "Holds the run after the update it is on. Nothing is saved, and the model stays open in its process while paused.",
    undo: "Resume paused training carries on from there.",
    connectsOut: false,
    source: LIFECYCLE,
  },
  "tuning.run.resume": {
    kind: "action",
    label: "Resume paused training",
    does: "Lets the paused run take its next update. Nothing is reloaded.",
    undo: "Pause it again.",
    connectsOut: false,
    source: LIFECYCLE,
  },
  "tuning.run.continue": {
    kind: "action",
    label: "Continue from latest save",
    does: "Queues the stopped run again from its latest save (step 0, 1, 4, 8 or 12), with its optimiser state, and repeats any updates made after it. It does not use the step selected for reading.",
    undo: "It can be stopped again; saved steps are kept.",
    connectsOut: false,
    source: `${LIFECYCLE} (restore_before_rewind)`,
  },
  "tuning.run.step": {
    kind: "setting",
    label: "Saved step",
    short: "Which save of this run the page reads: its adapter, the measured update and the answer-target probabilities at that step.",
    choices: [["0, 1, 4, 8 or 12", "The steps the recipe saves; only those that exist are listed."]],
    defaultValue: "None: you choose one",
    defaultWhy: NO_REASON,
    range: "The run's saved steps. A step named in the address but not saved is kept and marked unavailable.",
    term: "Checkpoint",
    notMeasured: "A choice of what to read.",
    source: "server/modellab/tuning/chat_run_routes.py (runs/{run_id}/steps/{step})",
  },
  "tuning.evidence.case": {
    kind: "setting",
    label: "Held-back case",
    short: "Which held-back case's replies are shown, from the original model and from the model with the saved adapter, both on the same passage and question.",
    choices: [["A case", "Shows both recorded replies, their status and their rubric scores."]],
    defaultValue: "The first case",
    defaultWhy: NO_REASON,
    range: "The cases in the saved comparison.",
    term: "Validation split",
    notMeasured: "A choice of what to show.",
    source: "web/src/features/tuning/ChatTuningEvidence.tsx Replies; server/modellab/tuning/chat_comparison.py",
  },
} as const satisfies Record<string, ControlExplanation>;
