/**
 * Train (`/train`): the GPT form, the model kind and presets, and the start button.
 *
 * Each GPT entry was written from the server code named in `source`, not from the
 * setting's name. Measurements are from `docs/experiments.md` (the guided-experiment
 * calibration: Tiny preset, built-in sample, character tokeniser, seeds 0 to 2, on a
 * 4-core shared virtual machine) or from the server's own field text; none is from
 * this computer unless it says so.
 *
 * The embedding and MiniLM forms still use drafts (below), kept from the earlier
 * `settingGuidance.ts` and listed as pending.
 */

import type { Choice, ControlExplanation, DraftExplanation, Measured, SettingExplanation } from "./types";

/** The registry id of a server-defined Train field: `train.<kind>.<field name>`. */
export function trainControlId(kind: string, name: string): string {
  return `train.${kind}.${name}`;
}

const EXPERIMENTS = "docs/experiments.md, the guided-experiment calibration (Tiny preset, built-in sample, character tokeniser, seeds 0 to 2) on a 4-core shared virtual machine, not on this computer";
const where = (section: string) => `${EXPERIMENTS}: "${section}"`;
const TINY_WHY = "It is the Tiny preset's value. The code says the architecture defaults are the Tiny preset \"so a first run finishes in about a minute on a CPU\" (server/modellab/kinds/gpt_kind.py, above FIELDS).";
const NO_REASON = "The code records no reason for this default.";

const wideOrDeep: Measured = {
  recorded: "With about the same number of parameters, 1 layer at width 128 ended with validation loss 1.79 and 8 layers at width 48 ended with 2.03 after 500 steps, in every seed. The deep run took about 2.4 times as long. The two runs differ in both the layers and the width, so this does not isolate either setting.",
  where: where("Wide and shallow against narrow and deep"),
};

const keepPart = "Kept: the switch is clear.";
const keepWhy = "With every part kept the model is the usual GPT. The server's switches default to true, which keeps the part (server/modellab/kinds/gpt_kind.py, the break-it switches).";
const breakItRange = "On or off. A model built without residual connections, the MLP or the causal mask cannot offer some Explore views; the server says which when you open it.";

function breakIt(label: string, short: string, keep: readonly [string, string], remove: readonly [string, string], term: string, source: string): SettingExplanation {
  return {
    kind: "setting", label, short, choices: [keep, remove], defaultValue: keepPart, defaultWhy: keepWhy, range: breakItRange, term,
    measured: { server: ["look_for", "why"], where: `server/modellab/kinds/gpt_kind.py FIELDS, the "${label}" switch; ${where("In short")}` },
    source,
  };
}

const location = (what: string): readonly Choice[] => [
  ["Lab data folder", `Keeps ${what} in the lab's own data folder.`],
  ["A registered folder", `Keeps ${what} on another drive registered under Storage. It must stay connected while the run uses it; a disconnected folder is listed but cannot be chosen.`],
];
const locationRange = "The lab data folder, or a storage location registered under Storage that is connected now. The server refuses any other value (`_check_field`).";

export const trainControls = {
  "train.screen.kind": {
    kind: "setting",
    label: "Model kind",
    short: "Chooses which model the form trains: a text generator that predicts the next token, or an encoder that turns text into vectors for search.",
    choices: [
      ["Text generator (GPT)", "Trains a GPT from fresh weights to predict the next token. Start here to follow how a model learns."],
      ["Embedding model from scratch", "Trains a small search encoder from fresh weights, using labelled questions and passages."],
      ["Adapt a pretrained embedding model", "Adapts MiniLM, which starts from learned weights, with labelled examples. It needs verified local MiniLM files."],
    ],
    defaultValue: "Text generator (GPT)",
    defaultWhy: "The address names no kind for a GPT. The code's comment says this keeps GPT addresses used by retry links working (web/src/features/train/TrainScreen.tsx TrainSettings); it records no other reason.",
    range: "The kinds the server lists (GET /api/kinds) that this screen has a form for, so a server that does not offer one of the three described here leaves it out of the list. Any other kind in the address shows \"This model kind is unavailable\".",
    term: null,
    noTermReason: "The lab's own name for the sort of model a form trains; it has no wider name.",
    notMeasured: "A choice of what to build, not an amount.",
    source: "web/src/features/train/TrainScreen.tsx TrainSettings; server/modellab/kinds/registry.py",
  },
  "train.screen.preset": {
    kind: "setting",
    label: "Presets",
    short: "Fills in layers, heads, width, context length and learning rate with one of three sizes. Every field stays editable.",
    choices: [
      ["Tiny", "2 layers, 2 heads, width 64, context 64, learning rate 0.003: about 0.1 million parameters with a vocabulary of about a hundred tokens."],
      ["Small", "4 layers, 4 heads, width 128, context 128, learning rate 0.001: about 0.8 million parameters."],
      ["Medium", "6 layers, 6 heads, width 288, context 256, learning rate 0.0006: about 6 million parameters. Check the memory and disk estimates first."],
    ],
    defaultValue: "Tiny: the fields start at its values.",
    defaultWhy: TINY_WHY,
    range: "Three presets. Pressing one overwrites those five fields. A preset shows as pressed only while all five fields hold its values.",
    term: null,
    noTermReason: "The lab's own name for these starting sizes. Tiny, Small and Medium are the lab's sizes, not standard ones.",
    measured: { recorded: "A Tiny run of 500 steps took about 14 seconds.", where: where("How the numbers were made") },
    source: "web/src/features/train/TrainForm.tsx applyPreset; server/modellab/model/gpt.py PRESETS; server/modellab/kinds/gpt_kind.py LEARNING_RATES",
  },
  "train.screen.start": {
    kind: "action",
    label: "Start training",
    does: "Sends these settings to the server, which checks them again, saves a new run and starts training it (or queues it while another run trains), then opens the run.",
    undo: "Starting cannot be undone, but on the run's page you can stop the run, which keeps what it saved, or delete it with its saved files.",
    connectsOut: false,
    source: "web/src/features/train/queries.ts startRun; server/modellab/training/routes.py new_run",
  },
  "train.screen.twenty_snapshots": {
    kind: "action",
    label: "About 20 across the run",
    does: "Sets Snapshot every to the training steps divided by 20, rounded down, and at least 1.",
    undo: "Type the earlier value back. Nothing is saved until you start the run.",
    connectsOut: false,
    source: "web/src/features/train/form.ts twentySnapshots",
  },

  "train.gpt.dataset_id": {
    kind: "setting",
    label: "Dataset",
    short: "The text the model learns from: every training batch is cut from its training split, and its held-back validation split is only measured.",
    choices: [
      ["A small dataset", "Learnt by heart sooner: the training loss keeps falling while the validation loss turns and rises."],
      ["A large dataset", "More to learn, and preparing its token files takes longer. A split of more than 16 MiB of tokens is read from disk as needed."],
    ],
    defaultValue: "The newest ready dataset.",
    defaultWhy: `${NO_REASON} Observed, not a reason: the list comes newest first (server/modellab/datasets/store.py list_datasets), so it is the one made most recently.`,
    range: "Ready datasets only. Each split must hold at least the context length plus one token, or the start is refused (\"dataset_too_small\"). With Epochs, the training split must also hold one full batch of sequences.",
    term: "Dataset",
    measured: { recorded: "On the built-in sample, a Tiny run of 1,500 steps reached its lowest validation loss, about 1.80, near step 700. It then rose to 2.23 while the training loss fell to 0.71.", where: where("Overfitting a tiny dataset") },
    source: "server/modellab/training/worker.py prepare_inputs; server/modellab/kinds/gpt_kind.py GPTKind.validate",
    technical: "A dataset the lab splits holds back a tenth of its text for validation (server/modellab/datasets/store.py VALIDATION_FRACTION).",
  },
  "train.gpt.tokeniser_id": {
    kind: "setting",
    label: "Tokeniser",
    short: "Turns the text into numbered tokens, the pieces the model reads and predicts. Its vocabulary sets the size of the token table and the scores.",
    choices: [
      ["Character", "One token per character: a small vocabulary, and each word takes several positions of the context."],
      ["Whole-word", "Known words take one position. Words it did not learn share one unknown token."],
      ["Byte-pair", "Learned joins cover more text per token. A larger vocabulary adds weights to the token table and more scores per prediction."],
    ],
    defaultValue: "The newest ready tokeniser fitted on the chosen dataset.",
    defaultWhy: `${NO_REASON} Observed, not a reason: the list comes newest first (server/modellab/tokenisers/store.py list_tokenisers).`,
    range: "Ready tokenisers fitted on the chosen dataset. With none, the form links to make one and Start stays unavailable.",
    term: "Tokeniser",
    measured: { recorded: "Measured per character, the 1,024-token byte-pair run was best near step 100, at validation loss 1.68 against the character run's 1.89. It then learnt the small sample by heart and ended at 2.45.", where: where("Characters against byte-pair tokens") },
    source: "server/modellab/training/worker.py prepare_inputs (read_ready_tokeniser)",
  },
  "train.gpt.n_layer": {
    kind: "setting",
    label: "Layers",
    short: "How many transformer blocks are stacked. Each block runs attention, then a feed-forward layer, on every position.",
    up: "More rounds of attention and feed-forward work for each token. Each block adds about 12 × width² parameters, with more memory for activations and more time per step.",
    down: "A smaller model with fewer rounds of processing and faster steps.",
    defaultValue: "2",
    defaultWhy: TINY_WHY,
    range: "Whole numbers from 1 to 12. Others are marked as you type and refused by the server.",
    term: "n_layer",
    measured: wideOrDeep,
    source: "server/modellab/model/gpt.py GPT (Block, GPTConfig.n_layer); server/modellab/training/loop.py model_config",
  },
  "train.gpt.n_head": {
    kind: "setting",
    label: "Attention heads",
    short: "How many parts each block's attention splits the width into. Each head computes its own attention pattern over the earlier positions.",
    up: "Each head works with fewer numbers (width ÷ heads). There are more attention scores to hold (heads × context² per window), and the same number of weights.",
    down: "Fewer, wider heads: fewer separate attention patterns and fewer scores, with the same number of weights.",
    defaultValue: "2",
    defaultWhy: TINY_WHY,
    range: "Whole numbers from 1 to 16, and the width must divide evenly between the heads. Otherwise the field says so and the server refuses the run.",
    term: "n_head",
    measured: { recorded: "At width 64, four heads ended with validation loss 1.90 and one head with 1.92; four were lower in every seed, by 0.02 to 0.04.", where: where("One head against four") },
    source: "server/modellab/model/gpt.py CausalSelfAttention; server/modellab/kinds/gpt_kind.py GPTKind.validate",
    technical: "Changing heads at a fixed width keeps the query, key, value and output weight matrices the same size.",
  },
  "train.gpt.n_embd": {
    kind: "setting",
    label: "Width",
    short: "How many numbers represent each token at every layer: the width of the residual stream and of every weight matrix in a block.",
    up: "More room for each token. Most parameters grow with the square of the width (about 12 × width² per block), so memory and time per step grow fast.",
    down: "A much smaller, faster model, with fewer numbers to carry what attention gathers.",
    defaultValue: "64",
    defaultWhy: TINY_WHY,
    range: "Whole numbers from 8 to 1,024, divisible by the number of heads. Others are marked as you type and refused by the server.",
    term: "d_model",
    measured: wideOrDeep,
    source: "server/modellab/model/gpt.py GPTConfig.n_embd (token and position tables, every Linear in Block)",
    technical: "Several weight tables grow with the width squared. The vocabulary also sets the size of the token embedding table.",
  },
  "train.gpt.block_size": {
    kind: "setting",
    label: "Context length",
    short: "The most consecutive tokens the model reads at once. Training windows are this long, and generation forgets anything earlier.",
    up: "Reaches further back. Attention compares every pair of positions, so its scores grow with the square of the length, and memory and time per step rise.",
    down: "Less work per window. Anything further back than this is outside the model's view.",
    defaultValue: "64",
    defaultWhy: TINY_WHY,
    range: "Whole numbers from 8 to 1,024. Both dataset splits must hold at least this many tokens plus one, or the start is refused (\"dataset_too_small\").",
    term: "Context length",
    measured: { server: ["too_low"], where: `server/modellab/kinds/gpt_kind.py FIELDS block_size, which quotes ${where("A tiny context")}` },
    source: "server/modellab/training/loop.py get_batch; server/modellab/model/gpt.py GPT.pos_emb (one row per position)",
  },
  "train.gpt.dropout": {
    kind: "setting",
    label: "Dropout",
    short: "The fraction of values set to zero at random while training: in the attention weights, in each attention and MLP output before it joins the residual stream, and in the input embeddings. Evaluation and generation keep them all.",
    up: "The model cannot lean on any single value, which can keep validation loss falling for longer. Learning is slower, and too much leaves too little signal.",
    down: "Keeps more of each signal. 0 turns dropout off.",
    defaultValue: "0",
    defaultWhy: `${NO_REASON} Observed, not a reason: in the calibration runs without dropout, validation loss kept falling until about step 700, past the default 500 steps.`,
    range: "From 0 to 0.5. Others are marked as you type and refused by the server.",
    term: "Dropout",
    measured: { recorded: "At 1,500 steps, dropout 0.2 ended with validation loss 1.80 against 2.23 without it. Both reached about 1.80 at their lowest.", where: where("Overfitting a tiny dataset") },
    source: "server/modellab/model/gpt.py nn.Dropout in CausalSelfAttention, Block and GPT",
  },
  "train.gpt.batch_size": {
    kind: "setting",
    label: "Batch size",
    short: "How many windows of text each update averages its gradient over. Each evaluation batch holds the same number.",
    up: "A steadier direction for each update. Each step reads batch × context tokens, so activation memory and time per step grow in proportion.",
    down: "Less memory and time per step. The gradient varies more from step to step, so the loss curve is noisier.",
    defaultValue: "32",
    defaultWhy: NO_REASON,
    range: "Whole numbers from 1 to 512. With Epochs, the training split must hold at least one full batch of sequences, or the start is refused.",
    term: "Batch size",
    notMeasured: "No experiment changes the batch size alone. \"A tiny context\" changes it together with the context length (256 windows of 8 against 32 of 64), so it does not isolate the batch size.",
    source: "server/modellab/training/loop.py get_batch, estimate_loss",
  },
  "train.gpt.steps": {
    kind: "setting",
    label: "Training steps",
    short: "How many weight updates the run makes. Each update uses one batch, and the learning-rate schedule stretches to end at the last one.",
    up: "Takes proportionally longer and gives more chances to learn. On a small dataset the validation loss can turn and rise while the training loss keeps falling.",
    down: "Quicker, but the model may still be improving when it stops.",
    defaultValue: "500",
    defaultWhy: NO_REASON,
    range: "Whole numbers from 1 to 100,000. The last step always evaluates and saves a full checkpoint.",
    term: "Training steps",
    measured: { recorded: "A Tiny run of 500 steps took about 14 seconds. At 1,500 steps on the built-in sample, validation loss was lowest near step 700 and then rose.", where: where("Overfitting a tiny dataset") },
    source: "server/modellab/training/loop.py train_gpt (while completed < steps); server/modellab/training/schedule.py lr_at",
  },
  "train.gpt.learning_rate": {
    kind: "setting",
    label: "Learning rate",
    short: "The peak learning rate, which scales each AdamW step. It rises during warm-up, then follows a cosine curve to a tenth of this at the last step, if any steps come after warm-up.",
    up: "Faster early progress, but steps can overshoot: the loss jumps about or stalls.",
    down: "Smoother but slower. The run may end before the model has learnt much.",
    defaultValue: "0.003",
    defaultWhy: "Tiny's rate. The code says the rate suits the model's size: \"a bigger model is knocked off course by a step that a small one takes in its stride\", so Small uses 0.001 and Medium 0.0006 (server/modellab/kinds/gpt_kind.py LEARNING_RATES).",
    range: "From 0.00001 to 0.1. Others are marked as you type and refused by the server.",
    term: "Learning rate",
    measured: { recorded: "At 0.05, validation loss ended at 2.44 (2.10 to 2.61) against 1.89 at 0.003. At 0.0001 it ended at 2.75.", where: where("Learning rate too high\" and \"Learning rate too low") },
    source: "server/modellab/training/schedule.py lr_at; server/modellab/training/loop.py make_optimiser",
  },
  "train.gpt.warmup_steps": {
    kind: "setting",
    label: "Warm-up steps",
    short: "For how many of the first updates the learning rate rises in equal amounts, from peak ÷ warm-up at update 1 to the full peak at update warm-up.",
    up: "More small early steps. A short run can spend much of its budget warming up.",
    down: "Reaches the peak sooner. At 0 there is no warm-up: update 1 uses almost the full rate, peak × (0.1 + 0.45 × (1 + cos(π ÷ steps))), which is over 99.99% of it at the default 500 steps and a tenth of it in a run of a single step.",
    defaultValue: "50",
    defaultWhy: `${NO_REASON} Observed, not a reason: it is a tenth of the default 500 steps.`,
    range: "Whole numbers from 0 to 10,000; 0 turns warm-up off. Above the number of training steps, the rate is still climbing at the last step and never decays. Equal to it, only the last step reaches the peak, and there is no decay.",
    term: "Warm-up steps",
    measured: { recorded: "At twice Tiny's rate (0.006), no warm-up ended with validation loss 2.38 against 1.78 with 50 warm-up steps.", where: where("No learning-rate warm-up") },
    source: "server/modellab/training/schedule.py lr_at",
  },
  "train.gpt.weight_decay": {
    kind: "setting",
    label: "Weight decay",
    short: "How strongly AdamW shrinks each weight matrix and embedding table at every update: each is multiplied by 1 − learning rate × this value.",
    up: "A stronger pull towards zero. This can restrain fitting the training text, or make useful patterns harder to fit.",
    down: "Less shrinkage. 0 turns it off.",
    defaultValue: "0.1",
    defaultWhy: NO_REASON,
    range: "From 0 to 1. Others are marked as you type and refused by the server.",
    term: "Weight decay",
    notMeasured: "No experiment in the repository changes the weight decay.",
    source: "server/modellab/training/loop.py make_optimiser",
    technical: "Biases and layer-norm scales and shifts (tensors with fewer than two dimensions) get no decay.",
  },
  "train.gpt.grad_clip": {
    kind: "setting",
    label: "Gradient clipping",
    short: "The limit on the combined size (norm) of all the gradients. Above it, every gradient is scaled down by the same factor before AdamW uses it.",
    up: "Lets more large gradients reach AdamW unchanged.",
    down: "Clipping acts more often, which changes later updates through AdamW's running averages. Lower limits were not measured. 0 turns clipping off; the norm is still measured and charted.",
    defaultValue: "1.0",
    defaultWhy: NO_REASON,
    range: "From 0 to 100; 0 turns clipping off. Others are marked as you type and refused by the server.",
    term: "Gradient clipping",
    measured: { server: ["too_low", "too_high"], where: `server/modellab/kinds/gpt_kind.py FIELDS grad_clip; ${where("No gradient clipping")}` },
    source: "server/modellab/training/loop.py clip_gradients, update_weights",
  },
  "train.gpt.seed": {
    kind: "setting",
    label: "Seed",
    short: "Fixes the random starting weights, the order of the training batches and any dropout. On a CPU with the same PyTorch version and thread count, the same settings train the same model; repeatability on a graphics processor was not measured.",
    choices: [
      ["Keep it", "Compare a change of one setting with everything else the same."],
      ["Change it", "See how much of a result is luck. No seed is better than another."],
    ],
    defaultValue: "0",
    defaultWhy: "The server's field text says any number is as good as any other, and 0 is simply the default.",
    range: "Whole numbers from 0 to 2,147,483,647 (2³¹ − 1). Larger numbers are refused.",
    term: "Seed",
    measured: { recorded: "Across seeds 0, 1 and 2, Tiny runs ended with validation loss between 1.89 and 1.90. The calibration notes say losses repeat by seed on a CPU with the same PyTorch and thread count.", where: where("How the numbers were made") },
    source: "server/modellab/training/loop.py prepare_gpt_state, train_gpt (torch.manual_seed); evaluation uses seed + 1",
  },
  "train.gpt.sampling": {
    kind: "setting",
    label: "Sampling",
    short: "How training windows are chosen: from random starting points, or in passes over the text cut into non-overlapping sequences in a shuffled order.",
    choices: [
      ["random", "Each window starts anywhere. Windows can overlap, and a short run can see some passages many times and miss others."],
      ["epochs", "Each pass uses every whole sequence once, in full batches, from a random offset. Leftover sequences are skipped for that pass."],
    ],
    defaultValue: "random",
    defaultWhy: `${NO_REASON} Observed, not a reason: the code calls random windows "the lab's default" (server/modellab/training/loop.py train_gpt).`,
    range: "random or epochs. Epochs needs at least one full batch of sequences in the training split, or the start is refused.",
    term: "Epoch",
    notMeasured: "No experiment compares the two.",
    source: "server/modellab/training/loop.py train_gpt; server/modellab/datasets/shards.py EpochOrder",
  },
  "train.gpt.eval_interval": {
    kind: "setting",
    label: "Evaluate every",
    short: "Updates between evaluations. Each measures loss on 20 batches of each split, writes a 200-token sample and records every layer's weight and gradient sizes.",
    up: "Less time spent evaluating, and fewer points on the validation curve and fewer samples.",
    down: "More points to compare. Each evaluation runs 40 batches without learning and writes a sample.",
    defaultValue: "50",
    defaultWhy: NO_REASON,
    range: "Whole numbers from 1 to 100,000. The last step always evaluates.",
    term: "evaluation interval",
    notMeasured: "The time one evaluation takes has not been measured on its own. Turn on Measure training phases to see it on this computer.",
    source: "server/modellab/training/loop.py train_gpt, evaluate, estimate_loss; server/modellab/training/lesson.py EVAL_BATCHES",
  },
  "train.gpt.checkpoint_interval": {
    kind: "setting",
    label: "Save every",
    short: "Updates between full checkpoints: the weights, AdamW's two running averages and the random state, enough to open the model or continue training.",
    up: "Less disk space and time spent saving, with more updates between points you can open or continue from.",
    down: "More points to open and compare. Each checkpoint is about three times the size of the weights and takes time to write.",
    defaultValue: "250",
    defaultWhy: NO_REASON,
    range: "Whole numbers from 1 to 100,000. The last step always saves a checkpoint, and so does stopping a run.",
    term: "checkpoint interval",
    notMeasured: "The Estimate panel estimates the disk these saves use. Save sizes were measured once to build that estimate; the time to save was not measured.",
    source: "server/modellab/training/loop.py train_gpt, save_checkpoint",
  },
  "train.gpt.save_initial": {
    kind: "setting",
    label: "Save starting weights",
    short: "Makes a full save at step 0, before the first update, so you can compare the starting weights with later saves.",
    choices: [
      ["On", "Keeps the starting point for comparison, at the cost of one more save on disk."],
      ["Off", "Uses less disk. The first save then comes from after an update."],
    ],
    defaultValue: "On",
    defaultWhy: `${NO_REASON} Observed, not a reason: the server's field text says what the save is for: "so you can inspect what the same model starts with and see what changes" (server/modellab/kinds/gpt_kind.py FIELDS save_initial).`,
    range: "On or off.",
    term: "Checkpoint",
    notMeasured: "A choice, not an amount. The Estimate panel includes the disk it takes.",
    source: "server/modellab/training/loop.py saves_initial_checkpoint, train_gpt",
  },
  "train.gpt.snapshot_interval": {
    kind: "setting",
    label: "Snapshot every",
    short: "Updates between snapshots: the weights alone, about a third of the size of a checkpoint, for Explore, Chat and the timeline. 0 saves none.",
    up: "Fewer snapshots: less disk, and fewer frames to watch the model change.",
    down: "More frames to inspect, with more writes and disk. Continuing a run needs a full checkpoint, not a snapshot.",
    defaultValue: "0 (none)",
    defaultWhy: `${NO_REASON} Observed, not a reason: at 0 a run writes no snapshots and uses no extra disk for them.`,
    range: "Whole numbers from 0 to 100,000; 0 turns snapshots off. A step that saves a checkpoint saves no snapshot.",
    term: "snapshot interval",
    notMeasured: "The Estimate panel estimates the disk snapshots use; their write time was not measured.",
    source: "server/modellab/training/loop.py train_gpt, save_snapshot",
  },
  "train.gpt.sample_prompt": {
    kind: "setting",
    label: "Sample prompt",
    short: "The text each evaluation's 200-token sample continues, at temperature 0.8 with a fixed sample seed. It does not change training.",
    choices: [
      ["Keep it", "Samples from different steps start the same way, so they differ only because the model changed."],
      ["Change it", "Start from text like the writing you want to continue."],
    ],
    defaultValue: "A single line break",
    defaultWhy: `${NO_REASON} Observed, not a reason: with it, the model continues as if from the start of a line.`,
    range: "Must not be empty; spaces and line breaks count. A prompt longer than the context length keeps only its last tokens.",
    term: null,
    noTermReason: "The lab's own name. Elsewhere the text a model continues is simply called a prompt.",
    notMeasured: "It changes what the sample shows, not how the model learns.",
    source: "server/modellab/training/loop.py evaluate (SAMPLE_TOKENS, SAMPLE_TEMPERATURE, SAMPLE_SEED); server/modellab/model/sampling.py generate",
  },
  "train.gpt.device": {
    kind: "setting",
    label: "Device",
    short: "Where the training calculations run: the CPU, or a graphics processor (mps on a Mac, cuda with an NVIDIA card).",
    choices: [
      ["auto", "The CPU for a model under 1,000,000 parameters, otherwise the best device this computer has."],
      ["cpu", "Repeatable by seed with the same PyTorch and thread count."],
      ["mps or cuda", "A graphics processor, when this computer has one."],
    ],
    defaultValue: "auto",
    defaultWhy: "The code says that for small models a graphics processor spends about as long launching each sum and copying data as doing it. It also says the 1,000,000 boundary is a judgement, not measured on every machine (server/modellab/training/worker.py AUTO_CPU_BELOW).",
    range: "auto, and the devices this computer reports. A device that is not available is refused (\"device_unavailable\").",
    term: "Device",
    notMeasured: "The boundary for auto was not measured on this computer. Measure training phases times a run on it.",
    source: "server/modellab/training/worker.py resolve_device; server/modellab/config.py pick_device",
  },
  "train.gpt.measure_phases": {
    kind: "setting",
    label: "Measure training phases",
    short: "Times each step's phases (data, transfer, forward, backward, optimiser, evaluation, checkpoint, snapshot) to show where the run spends its time.",
    choices: [
      ["On", "On a graphics processor each mark waits for the work already sent to finish, which can slow the run."],
      ["Off", "No extra clock readings or waits."],
    ],
    defaultValue: "Off",
    defaultWhy: `${NO_REASON} Observed, not a reason: off, training takes no extra clock readings or device waits (server/modellab/training/timing.py untimed).`,
    range: "On or off.",
    term: "Profiling",
    notMeasured: "Its own overhead has not been measured. The times it records appear on the run's page.",
    source: "server/modellab/training/timing.py PhaseTiming; server/modellab/training/loop.py train_gpt",
  },
  "train.gpt.measure_weight_updates": {
    kind: "setting",
    label: "Measure weight updates",
    short: "After each update, compares every weight with a copy from before it and records one number: the size (norm) of the change across all the weights together.",
    choices: [
      ["On", "Holds a copy of the weights and compares every value after each update, which takes memory and time."],
      ["Off", "Ordinary training, without the copy."],
    ],
    defaultValue: "Off",
    defaultWhy: `${NO_REASON} Observed, not a reason: off, no copy is held.`,
    range: "On needs the CPU and a model whose copy fits in 64 MiB (about 16.7 million parameters); otherwise the start is refused. For a model of 1,000,000 parameters or more, Device auto picks a graphics processor when this computer has one, so set Device to cpu.",
    term: "Weight movement",
    notMeasured: "Its cost is recorded for each step of a run that uses it, on that run's page; nothing is measured before the run.",
    source: "server/modellab/training/weight_updates.py WeightUpdateMeasurement, weight_update_budget",
  },
  "train.gpt.token_location_id": {
    kind: "setting",
    label: "Training token files",
    short: "The folder that holds this run's encoded training and validation tokens.",
    choices: location("the token files"),
    defaultValue: "Lab data folder",
    defaultWhy: NO_REASON,
    range: locationRange,
    term: null,
    noTermReason: "A choice of folder, which has no wider name.",
    notMeasured: "A choice of folder, not an amount.",
    source: "server/modellab/training/worker.py prepare_inputs (token_source location_id)",
  },
  "train.gpt.token_read_mode": {
    kind: "setting",
    label: "Training data loading",
    short: "How the token files are read: whole splits into memory, or windows from disk as they are needed (memory mapping).",
    choices: [
      ["Automatic", "Loads each split of up to 16 MiB into memory and maps larger ones."],
      ["Read token windows from disk", "Maps both splits, even small ones, so no split is loaded whole. Disk reads can take time; the system can keep recent pages in memory."],
    ],
    defaultValue: "Automatic",
    defaultWhy: NO_REASON,
    range: "Automatic or Read token windows from disk. Any other value is refused.",
    term: "Memory mapping",
    notMeasured: "The two modes' speed was not compared. Measure training phases shows the data phase's time on this computer.",
    source: "server/modellab/training/worker.py prepare_training_inputs; server/modellab/datasets/shards.py MAP_ABOVE_BYTES",
  },
  "train.gpt.checkpoint_location_id": {
    kind: "setting",
    label: "Checkpoints and snapshots",
    short: "The folder where this run saves its checkpoints and snapshots.",
    choices: location("the saved weights"),
    defaultValue: "Lab data folder",
    defaultWhy: NO_REASON,
    range: locationRange,
    term: "Checkpoint",
    notMeasured: "A choice of folder, not an amount.",
    source: "server/modellab/training/worker.py (locations.location_root)",
  },
  "train.gpt.use_position": breakIt(
    "No position embeddings",
    "Removes the table of position vectors, so each token enters the model as its embedding alone.",
    ["Keep positions", "The model can learn from explicit position information."],
    ["Remove positions", "Tests what order it can learn without that table. The causal mask, if kept, still limits what each position sees."],
    "Position embedding", "server/modellab/model/gpt.py GPT (use_position, pos_emb)",
  ),
  "train.gpt.use_causal_mask": breakIt(
    "No causal mask",
    "Removes the mask that stops each position attending to later tokens.",
    ["Keep causal mask", "Each position predicts without seeing the answer first, as in generation."],
    ["Remove causal mask", "Later tokens are visible during training. The model can copy its target, so a low loss gives a misleading picture of generation."],
    "Causal mask", "server/modellab/model/gpt.py CausalSelfAttention (use_causal_mask)",
  ),
  "train.gpt.use_residual": breakIt(
    "No residual connections",
    "Makes each layer's output replace the residual stream instead of being added to it.",
    ["Keep residual connections", "Earlier information and gradients have a direct route through the model."],
    ["Remove residual connections", "Each calculation replaces its input. Deeper models can be much harder to train."],
    "residual connections", "server/modellab/model/gpt.py Block (use_residual)",
  ),
  "train.gpt.use_layer_norm": breakIt(
    "No layer norm",
    "Removes all the layer norms: the two in each block and the final one.",
    ["Keep layer norm", "Each token's vector is rescaled before each layer."],
    ["Remove layer norm", "The sizes of those numbers can drift as the weights change."],
    "Layer norm", "server/modellab/model/gpt.py Block, GPT (use_layer_norm)",
  ),
  "train.gpt.use_mlp": breakIt(
    "No MLP",
    "Builds every block with attention alone, without its feed-forward layer.",
    ["Keep feed-forward layers", "Each token has a layer that works on what attention brought in."],
    ["Remove feed-forward layers", "A smaller model with fewer weights and less work per token."],
    "MLP", "server/modellab/model/gpt.py Block (use_mlp)",
  ),
  "train.gpt.tie_weights": breakIt(
    "No weight tying",
    "Gives the output projection its own weights instead of reusing the token embedding table.",
    ["Keep shared weights", "One table reads input tokens and scores the next token, saving a vocabulary's worth of weights."],
    ["Give scoring its own weights", "The two tables learn separately, and the model is larger."],
    "Weight tying", "server/modellab/model/gpt.py GPT (tie_weights)",
  ),
} as const satisfies Record<string, ControlExplanation>;

/* Drafts: still pending. Kept from `settingGuidance.ts` so nothing is lost. */

function higherLower(label: string, short: string, higher: string, lower: string, technical?: string): DraftExplanation {
  return { kind: "draft", label, short, choices: [["Higher", higher], ["Lower", lower]], ...(technical ? { technical } : {}) };
}

const largerRate = "Weights can change more quickly. If adjustments overshoot, loss may jump or rise.";
const smallerRate = "More cautious updates can help when loss jumps. At a very small rate, the run can end with little learning.";

const bundle = (label: string): DraftExplanation => ({
  kind: "draft", label,
  short: "The saved passages, questions, grades and split assignments for encoder training.",
  choices: [["For a first run", "Prepare the field-station example in Embeddings to practise on labelled questions."],
    ["For your task", "Choose a bundle with useful passages and labelled unrelated passages. Held-back questions check whether ranking transfers."]],
});

const checkpointLocation: DraftExplanation = {
  kind: "draft", label: "Checkpoint location",
  short: "The folder that holds the saved model and the full state needed to continue training.",
  choices: [["Lab data folder", "Start here if there is room for the planned saves."],
    ["Registered folder", "Use another drive if you need space. Keep it connected to save, open or continue this model."]],
};

const encoderShared = (kind: "embedding" | "minilm"): Record<string, DraftExplanation> => ({
  [trainControlId(kind, "steps")]: higherLower("Updates",
    "The number of updates that adjust the encoder to rank useful passages for training questions.",
    "Practise longer at more time cost. Check whether held-back rankings improve as well.",
    "Get a quicker trial with fewer chances for the weights to change."),
  [trainControlId(kind, "checkpoint_interval")]: higherLower("Checkpoint interval",
    "The number of updates between full saves. A full save lets you reopen the model or continue training.",
    "Fewer full saves use less disk space, with more updates between points you can resume from.",
    "More frequent saves let you compare changes and resume closer to an interruption, at a disk and time cost.",
    "The completed run also saves its final update."),
  [trainControlId(kind, "batch_queries")]: higherLower("Questions per update",
    "The maximum number of training questions in one weight update.",
    "Average over more questions when available. Their passage comparisons need more work and memory.",
    "Use less memory per update. A single question can have more influence on that update."),
  [trainControlId(kind, "temperature")]: higherLower("Training temperature",
    "Divides passage similarity scores before they become shares used in the training loss.",
    "Make the shares more even. Differences in similarity have less effect on the loss.",
    "Make the biggest scores take more of the share. A wrong top-ranked passage can stand out more strongly."),
  [trainControlId(kind, "learning_rate")]: higherLower("Learning rate",
    "The scale of each AdamW weight update. This rate stays fixed during encoder training.", largerRate, smallerRate),
  [trainControlId(kind, "dropout")]: higherLower("Dropout",
    "The fraction of values randomly zeroed in dropout layers during training. Evaluation and use keep those values.",
    "More random gaps can reduce reliance on particular signals. Too much can make useful patterns harder to learn.",
    "Keep more of the signal in each update. Use 0 to turn dropout off."),
  [trainControlId(kind, "checkpoint_location_id")]: checkpointLocation,
  [trainControlId(kind, "pair_bundle_id")]: bundle(kind === "embedding" ? "Saved corpus" : "Saved pair bundle"),
});

export const trainDrafts: Record<string, DraftExplanation> = {
  ...encoderShared("embedding"),
  ...encoderShared("minilm"),
  [trainControlId("embedding", "seed")]: {
    kind: "draft", label: "Random seed",
    short: "Sets the scratch encoder’s random starting weights, question order and dropout.",
    choices: [["Keep it", "Compare one setting under the same run conditions."],
      ["Change it", "Try another random start and question order. There is no better seed number."]],
  },
  [trainControlId("minilm", "seed")]: {
    kind: "draft", label: "Random seed",
    short: "Sets random choices for question order and dropout during MiniLM adaptation. The saved starting weights are fixed.",
    choices: [["Keep it", "Compare one setting under the same run conditions."],
      ["Change it", "Try another order and dropout pattern. There is no better seed number."]],
  },
  "train.minilm.confirm_private": {
    kind: "draft", label: "Confirm local use of this private pair bundle",
    short: "Give permission to use this private bundle on the lab computer for this run.",
    choices: [["Confirm", "Use this when you intend to train on these saved private examples."],
      ["Leave unchecked", "Keep the training check and start actions unavailable for this bundle."]],
  },
};
