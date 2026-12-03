/** Explanations for the settings Train exposes from the three native model kinds. */

export interface ControlGuidance {
  what: string;
  choices: readonly (readonly [label: string, effect: string])[];
  technical?: string;
}

function higherLower(what: string, higher: string, lower: string, technical?: string): ControlGuidance {
  return { what, choices: [["Higher", higher], ["Lower", lower]], technical };
}

export const datasetGuidance: ControlGuidance = {
  what: "The training split supplies the text the model practises on. The validation split is held back for checking.",
  choices: [["For a first run", "Use the built-in sample to see the whole process quickly."],
    ["For your task", "Choose examples like the writing you want it to continue. Check held-back loss to see if the patterns carry over."]],
};

export const tokeniserGuidance: ControlGuidance = {
  what: "A tokeniser fitted on this dataset turns text into the numbered pieces the model reads and predicts.",
  choices: [["Character", "Easy to trace one character at a time. Each word usually uses several positions."],
    ["Whole-word", "Known words can use one position. Missing pieces share an unknown ID."],
    ["Byte-pair", "Learned joins save positions where pieces repeat. A larger vocabulary takes more weights and scores."]],
};

export const checkpointLocationGuidance: ControlGuidance = {
  what: "The folder that holds the saved model and the full state needed to continue training.",
  choices: [["Lab data folder", "Start here if there is room for the planned saves."],
    ["Registered folder", "Use another drive if you need space. Keep it connected to save, open or continue this model."]],
};

export const bundleGuidance: ControlGuidance = {
  what: "The saved passages, questions, grades and split assignments for encoder training.",
  choices: [["For a first run", "Prepare the field-station example in Embeddings to practise on labelled questions."],
    ["For your task", "Choose a bundle with useful passages and labelled unrelated passages. Held-back questions check whether ranking transfers."]],
};

export const privateBundleGuidance: ControlGuidance = {
  what: "Give permission to use this private bundle on the lab computer for this run.",
  choices: [["Confirm", "Use this when you intend to train on these saved private examples."],
    ["Leave unchecked", "Keep the training check and start actions unavailable for this bundle."]],
};

const savedChecks = higherLower(
  "The number of updates between full saves. A full save lets you reopen the model or continue training.",
  "Fewer full saves use less disk space, with more updates between points you can resume from.",
  "More frequent saves let you compare changes and resume closer to an interruption, at a disk and time cost.",
  "The completed run also saves its final update.",
);

const dropout = higherLower(
  "The fraction of values randomly zeroed in dropout layers during training. Evaluation and use keep those values.",
  "More random gaps can reduce reliance on particular signals. Too much can make useful patterns harder to learn.",
  "Keep more of the signal in each update. Use 0 to turn dropout off.",
);

const gptSteps = higherLower(
  "How many times the optimiser updates the weights. Each update uses one batch.",
  "More updates take longer and give more chances to learn. Check for rising held-back loss even if training loss keeps falling.",
  "Run a quicker check with fewer changes to the weights. The model may still be learning when it stops.",
);

const smallerRate = "More cautious updates can help when loss jumps. At a very small rate, the run can end with little learning.";
const largerRate = "Weights can change more quickly. If adjustments overshoot, loss may jump or rise.";

const gpt: Record<string, ControlGuidance> = {
  dataset_id: datasetGuidance,
  tokeniser_id: tokeniserGuidance,
  n_layer: higherLower(
    "How many processing blocks the model applies to each token in succession.",
    "More stages can process information in more steps. They add weights, training memory and time.",
    "Fewer stages make a lighter model and a shorter path to inspect. There are fewer rounds of processing.",
  ),
  n_head: higherLower(
    "How many separate attention calculations each block uses to mix information across positions.",
    "At the same width, more heads each get fewer numbers. This changes how attention is split and can use more score memory.",
    "Fewer heads each get more numbers at that same width. There are fewer separate mixes.",
    "Width must divide evenly between heads. Changing heads at fixed width keeps the size of the query, key, value and output weight matrices.",
  ),
  n_embd: higherLower(
    "Width is how many numbers describe each token at each layer. The tokeniser sets the vocabulary.",
    "More features for each token, with more weights, more memory and more work per update.",
    "Fewer features for each token, but a smaller model that is quicker to train and inspect.",
    "In the default build, several weight tables grow with width squared. The vocabulary also affects the size of the token embedding table.",
  ),
  block_size: higherLower(
    "The maximum number of consecutive tokens the model reads together, in training and when it makes a prediction.",
    "Reach further back in the text. Each window costs more memory and time as attention compares more positions.",
    "Use less work per window. Details further back are outside its input.",
    "The number of attention scores per head in the default training calculation grows with the square of the window length. Both dataset splits must be long enough.",
  ),
  dropout,
  batch_size: higherLower(
    "The number of text windows used together to calculate one weight update.",
    "Average over more windows for a steadier estimate of the gradient. Each update takes more work and memory.",
    "Use fewer windows and less memory each update. The gradient can vary more between batches.",
  ),
  steps: gptSteps,
  learning_rate: higherLower(
    "Sets the scale of the weight updates. This is the top rate in the usual GPT schedule.",
    largerRate, smallerRate,
    "The rate rises during warm-up, then follows a cosine curve down to one tenth of the top rate when there are updates after warm-up.",
  ),
  warmup_steps: higherLower(
    "The number of starting updates over which the learning rate rises towards the chosen rate.",
    "Spend longer on cautious early updates. A short run may spend much of its budget warming up.",
    "Reach the chosen rate sooner. Large early gradients can make loss jump. Use 0 to skip warm-up.",
  ),
  weight_decay: higherLower(
    "How strongly AdamW shrinks weight matrices and embedding tables alongside the learning update.",
    "Shrink those weights more. This can restrain fitting the training text too closely, or make it harder to fit useful patterns.",
    "Shrink the weights less, or choose 0 to skip shrinkage. Compare held-back loss to judge the effect.",
    "The learning rate also scales this shrinkage. Biases and layer normalisation weights are excluded.",
  ),
  grad_clip: higherLower(
    "The largest combined gradient size AdamW receives before it works out a weight update.",
    "Allow larger gradients through unchanged. A large gradient can have more influence on this and later updates.",
    "Scale down large gradients more often, which can also damp useful signals. The value 0 turns clipping off.",
    "Clipping rescales every gradient by the same factor when their combined length exceeds the limit.",
  ),
  seed: {
    what: "Sets the random choices for starting weights and training batches.",
    choices: [["Keep it", "Use the same seed and run conditions to compare one setting."],
      ["Change it", "Try the same setup with another random start. There is no better seed number."]],
  },
  sampling: {
    what: "Controls where the training windows come from and the order the model sees them.",
    choices: [["Random windows", "Draw windows independently. Some text can repeat and some may be missed on a short run."],
      ["Epochs", "Work through shuffled, non-overlapping windows in full batches. A pass starts from a chosen offset and can leave a tail out."]],
  },
  eval_interval: higherLower(
    "The number of training updates between checks of loss and example continuations.",
    "Check less often and spend less time evaluating. You get fewer points to see when held-back loss changes.",
    "Check more often for a closer view of the curve. Each check takes extra work and leaves the weights as they were.",
  ),
  checkpoint_interval: savedChecks,
  save_initial: {
    what: "Makes a full save before the first training update.",
    choices: [["Save starting weights", "Inspect the model’s starting numbers and compare them with later saves. This uses extra disk space."],
      ["Skip starting save", "Use less disk space. The first saved model then comes from after an update."]],
  },
  snapshot_interval: higherLower(
    "The number of updates between lighter saves for inspection and generation. Set 0 to turn snapshots off.",
    "Leave more updates between snapshots to use less disk space.",
    "Get more points to inspect, with extra writes and disk use. Continuing training needs a full save.",
    "The lab skips the snapshot on a step that saves a full checkpoint.",
  ),
  sample_prompt: {
    what: "The opening text that the model continues when the lab writes an evaluation sample.",
    choices: [["Keep it", "Compare changes across saves from the same starting text."],
      ["Change it", "Try a beginning like the text you want to continue. The model reads the tail if it exceeds the context window."]],
    technical: "An empty value is refused. Spaces and line breaks are pieces of text and can be used.",
  },
  device: {
    what: "The processor that carries out the training calculations.",
    choices: [["Auto", "Start here. The lab chooses CPU for small models and an available accelerator for larger ones."],
      ["CPU", "A sensible choice for Tiny and repeatable comparisons on the same machine."],
      ["MPS or CUDA", "Try an available graphics processor for a larger run. Check time and memory on your computer."]],
  },
  measure_phases: {
    what: "Records how much time preparation, updates, evaluation and saving take.",
    choices: [["On", "Find where time goes. GPU timing waits for work to finish and can affect the timing of a run."],
      ["Off", "Use ordinary training when you do not need timings for the separate phases."]],
  },
  measure_weight_updates: {
    what: "Compares weights before and after each update to measure how far they moved.",
    choices: [["On", "Use CPU and an admitted model to measure changes. The extra copies and comparisons use memory and time."],
      ["Off", "Use ordinary training when you only need the usual loss and saved weights."]],
    technical: "The lab budgets up to 64 MiB for the additional measurement arrays.",
  },
  token_location_id: {
    what: "The folder for this run’s saved training and validation token files.",
    choices: [["Lab data folder", "Keep the usual local setup when there is room."],
      ["Registered folder", "Use another drive for the token files if needed. It must stay connected while the run uses them."]],
  },
  token_read_mode: {
    what: "How the lab reads prepared token files into training and validation windows.",
    choices: [["Automatic", "Keep small splits in memory for direct access. Larger splits are read as needed."],
      ["Read token windows from disk", "Read pages of both splits as needed. This avoids loading whole splits, but disk access can cost time."]],
    technical: "Automatic loads a split up to 16 MiB. Both modes use memory for the model and optimiser, and the system can cache recently read disk pages.",
  },
  checkpoint_location_id: checkpointLocationGuidance,
  use_position: {
    what: "Position embeddings give each token numbers that describe its place in the window.",
    choices: [["Keep positions", "Use the usual GPT setup so it can learn from explicit position information."],
      ["Remove positions", "Test what order it can learn without that table. A causal mask, when kept, still limits what each position can see."]],
  },
  use_causal_mask: {
    what: "The causal mask limits each position to itself and earlier tokens.",
    choices: [["Keep causal mask", "Use this for generation. It practises predicting without seeing the answer first."],
      ["Remove causal mask", "Expose later tokens during practice. The model can copy the target, so low loss can give a misleading picture of generation."]],
  },
  use_residual: {
    what: "Residual connections add a block’s changes to the information already passing through it.",
    choices: [["Keep residual connections", "Give earlier information and gradients a direct route through the model."],
      ["Remove residual connections", "Test what happens when each calculation replaces its input. Deeper models can be harder to train."]],
  },
  use_layer_norm: {
    what: "Layer norm rescales the numbers for each token before they go into other calculations.",
    choices: [["Keep layer norm", "Use the usual setup to manage the scale of the inputs each block receives."],
      ["Remove layer norm", "Test how learning behaves when those numbers can drift in size as weights change."]],
  },
  use_mlp: {
    what: "The feed-forward part processes each token separately after attention mixes information.",
    choices: [["Keep feed-forward layers", "Give each token more ways to process what attention brought in."],
      ["Remove feed-forward layers", "Try a smaller model with fewer weights and less per-token processing."]],
  },
  tie_weights: {
    what: "Weight tying uses the same token table to read input IDs and to help score the next token.",
    choices: [["Keep shared weights", "Use one table for both jobs and save parameters and memory."],
      ["Give scoring its own weights", "Let the two tables learn separately. The extra table makes the model larger."]],
  },
};

const encoderLearning = higherLower(
  "The scale of each AdamW weight update. This rate stays fixed during encoder training.",
  largerRate, smallerRate,
);

const encoder: Record<string, ControlGuidance> = {
  steps: higherLower(
    "The number of updates that adjust the encoder to rank useful passages for training questions.",
    "Practise longer at more time cost. Check whether held-back rankings improve as well.",
    "Get a quicker trial with fewer chances for the weights to change.",
  ),
  checkpoint_interval: savedChecks,
  batch_queries: higherLower(
    "The maximum number of training questions in one weight update.",
    "Average over more questions when available. Their passage comparisons need more work and memory.",
    "Use less memory per update. A single question can have more influence on that update.",
  ),
  temperature: higherLower(
    "Divides passage similarity scores before they become shares used in the training loss.",
    "Make the shares more even. Differences in similarity have less effect on the loss.",
    "Make the biggest scores take more of the share. A wrong top-ranked passage can stand out more strongly.",
  ),
  learning_rate: encoderLearning,
  dropout,
  checkpoint_location_id: checkpointLocationGuidance,
};

const scratchSeed: ControlGuidance = {
  what: "Sets the scratch encoder’s random starting weights, question order and dropout.",
  choices: [["Keep it", "Compare one setting under the same run conditions."],
    ["Change it", "Try another random start and question order. There is no better seed number."]],
};

const minilmSeed: ControlGuidance = {
  what: "Sets random choices for question order and dropout during MiniLM adaptation. The saved starting weights are fixed.",
  choices: [["Keep it", "Compare one setting under the same run conditions."],
    ["Change it", "Try another order and dropout pattern. There is no better seed number."]],
};

export function settingGuidance(kind: "gpt" | "embedding" | "minilm", name: string): ControlGuidance | undefined {
  if (kind === "gpt") return gpt[name];
  if (name === "seed") return kind === "embedding" ? scratchSeed : minilmSeed;
  return encoder[name];
}

export const modelKindLabels: Record<string, string> = {
  gpt: "Text generator (GPT)",
  embedding: "Embedding model from scratch",
  minilm: "Adapt a pretrained embedding model",
};

export const modelKindGuidance: Record<string, string> = {
  gpt: "Train a text generator from fresh weights. Start here to follow how a model learns to predict the next token.",
  embedding: "Train a small search encoder from fresh weights. Use labelled questions and passages to see how ranking changes.",
  minilm: "Adapt an existing search encoder with labelled examples. It starts with learned weights and needs verified local MiniLM files.",
};
