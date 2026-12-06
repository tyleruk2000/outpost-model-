/**
 * Model tree (`/model-tree`): growing a tree of models (full fine-tune, adapter, merges,
 * quantised copies) from one finished native fine-tune, and opening saved trees.
 *
 * Written from `server/modellab/model_tree/` and `server/modellab/model/lora.py`,
 * `quantise.py`, and `web/src/features/modelTree/`.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const ONE_JOB = "The lab grows one tree at a time; a second is refused as busy until the first ends (server/modellab/model_tree/service.py ModelTreeService.grow).";

export const modelTreeControls = {
  "modelTree.grow.run": {
    kind: "setting",
    label: "Fine-tune to grow from",
    short: "Which finished fine-tune supplies the tree: its step 0 is the base (the parent's exact weights) and its last save is the full fine-tune; its new dataset trains the adapter and measures every model.",
    choices: [["A finished fine-tune", "Its first and last saves are read, never changed; the tree is saved in a new folder of its own."]],
    defaultValue: "The first finished fine-tune in the runs list",
    defaultWhy: `${NO_REASON} Observed, not a reason: it is the first eligible run in the lab's catalogue order.`,
    range: "Only GPT runs made by Fine-tune a saved GPT that have finished, with a full save at step 0 and a later save. Anything else is refused with the reason (server/modellab/model_tree/build.py _child).",
    term: "Fine-tuning",
    notMeasured: "Nothing about the choice itself is measured; every number the tree shows is measured when it grows.",
    source: "server/modellab/model_tree/build.py grow, _child; web/src/features/modelTree/api.ts canGrow",
  },
  "modelTree.grow.rank": {
    kind: "setting",
    label: "Adapter rank",
    short: "How many columns B has and how many rows A has in each adapted layer: the adapter learns rank × (inputs + outputs) numbers per layer, and its change to a weight can have at most that many independent directions.",
    up: "More numbers to learn and a larger adapter file; the change can take more shapes, so it can come closer to what a full fine-tune does.",
    down: "Fewer numbers and a smaller file; rank 1 makes every adapted layer's change a single row pattern repeated with different strengths.",
    defaultValue: "4",
    defaultWhy: "The LoRA paper's example of a large saving used r = 4 with only the query and value matrices adapted (Hu et al., 2021, section 4.2); the code records no other reason (server/modellab/model_tree/build.py DEFAULT_RANK).",
    range: "1, 2, 4 or 8. Any other value is refused by the server's request check; a rank wider than the model's layers is refused with the reason.",
    term: "LoRA",
    measured: { live: "The adapter's numbers learned, file size and held-back loss are measured when the tree grows and shown on it." },
    source: "server/modellab/model/lora.py LoRALinear, add_adapters; server/modellab/model_tree/routes.py Grow",
  },
  "modelTree.grow.learning_rate": {
    kind: "setting",
    label: "Adapter learning rate",
    short: "The peak learning rate for the adapter's AdamW updates, with the fine-tune's own schedule (no warm-up, then cosine decay to a tenth); empty uses the fine-tune's rate, so only the method differs.",
    up: "Bigger steps for A and B: the adapter moves further in the same number of updates, until steps too large make the loss jump about or rise.",
    down: "Smaller steps: B starts at zero, so a small rate can leave the adapter close to the base after a short run.",
    defaultValue: "Empty: the fine-tune's own learning rate",
    defaultWhy: "So the adapter and the full fine-tune differ only in what they train (server/modellab/model_tree/routes.py Grow).",
    range: "Empty, or from 0.00001 to 0.01, the same bounds as Fine-tune a saved GPT. The screen and the server both refuse anything else.",
    term: "Learning rate",
    measured: { live: "The adapter's training loss at every update and its held-back loss are shown on the tree." },
    source: "server/modellab/model_tree/build.py grow; server/modellab/training/schedule.py lr_at",
  },
  "modelTree.grow.confirm_private": {
    kind: "setting",
    label: "Use this fine-tune’s private data",
    short: "Allows a fine-tune trained on private data, or from a private parent, to be read for this one tree.",
    choices: [["Ticked", "Grow the tree becomes available."], ["Clear", "Grow the tree stays unavailable for this fine-tune."]],
    defaultValue: "Clear",
    defaultWhy: "The server refuses a private fine-tune without this confirmation (server/modellab/model_tree/build.py _child).",
    range: "Ticked or clear. Shown only for a private fine-tune; it clears when another fine-tune is chosen.",
    term: null,
    noTermReason: "A confirmation the lab asks for, not a term used outside it.",
    notMeasured: "A confirmation; nothing is measured.",
    source: "server/modellab/model_tree/build.py _child; web/src/features/modelTree/ModelTree.tsx GrowForm",
  },
  "modelTree.grow.grow": {
    kind: "action",
    label: "Grow the tree",
    does: `Reads the fine-tune's first and last saves and its data, trains the adapter, makes the merges and quantised copies, measures each, and saves them as new files in a new folder. ${ONE_JOB}`,
    undo: "The run and its data are not changed. Delete this tree, below the saved tree or on Storage (Model trees), removes the tree after a preview; the fine-tune it grew from stays.",
    connectsOut: false,
    source: "server/modellab/model_tree/build.py grow; server/modellab/model_tree/routes.py grow",
  },
  "modelTree.grow.stop": {
    kind: "action",
    label: "Stop growing",
    does: "Asks the running job to stop at its next check; the half-made folder is removed and nothing is kept.",
    undo: "Grow the tree again to start over.",
    connectsOut: false,
    source: "server/modellab/model_tree/service.py ModelTreeService.status; server/modellab/model_tree/build.py grow",
  },
  "modelTree.trees.tree": {
    kind: "setting",
    label: "Saved tree",
    short: "Which saved tree is drawn below: each holds the measurements made when it grew, read back from its tree.json.",
    choices: [["A saved tree", "Shown with its fine-tune, its rank and when it was grown."]],
    defaultValue: "The newest tree",
    defaultWhy: `${NO_REASON} Observed, not a reason: the list is newest first and a newly grown tree is opened.`,
    range: "Trees saved in this lab's model_tree folder.",
    term: "Model tree",
    notMeasured: "Choosing reads saved numbers; nothing is measured again.",
    source: "server/modellab/model_tree/build.py list_trees, read_tree",
  },
  "modelTree.trees.confirm_private": {
    kind: "setting",
    label: "Open this private tree",
    short: "Allows a tree grown from private data to be read and drawn; its weights and losses come from that data.",
    choices: [["Ticked", "The tree is read and drawn."], ["Clear", "The tree stays closed."]],
    defaultValue: "Clear",
    defaultWhy: "The server refuses a private tree without this confirmation (server/modellab/model_tree/build.py read_tree).",
    range: "Ticked or clear. Shown only for a private tree.",
    term: null,
    noTermReason: "A confirmation the lab asks for, not a term used outside it.",
    notMeasured: "A confirmation; nothing is measured.",
    source: "server/modellab/model_tree/build.py read_tree; web/src/features/modelTree/ModelTree.tsx SavedTree",
  },
} as const satisfies Record<string, ControlExplanation>;
