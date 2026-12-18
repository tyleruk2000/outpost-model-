/**
 * The teaching text of Train and Runs: the training loop, its loss and learning rate,
 * gradients, checkpoints, the hardware, experiments, and one step in slow motion.
 * Loaded when a panel first asks for one of its topics (see `../explain.ts`).
 */

import type { ExplainEntry, TrainingTopic } from "../explain";

export const entries: Record<TrainingTopic, ExplainEntry> = {
  ngram_fit: {
    title: "How one pass becomes a model",
    body: "Imagine reading a line with a finger on the next token. Read its preceding token, find that history’s row and add one beside the next token. Move your finger forward and repeat. A trigram keeps rows for two preceding tokens as well. Only combinations that occurred need space. Longer histories can give more specific predictions, but the table can grow and many histories are seen just once.",
    excerpt: "ngram_fit",
  },
  ngram_probability: {
    title: "From observations to a chance",
    body: "A row counts what followed one particular history. Smoothing adds the same positive amount to every possible next token. This gives unseen successors a chance and takes some probability away from common ones. An entirely unseen row gives equal chances across the vocabulary. A neural model can share learned information across histories through its weights.",
    excerpt: "ngram_probability",
  },
  ngram_score: {
    title: "Test a prediction against what came next",
    body: "Cover one held-back token. Give the model only preceding tokens, look up its chance for the covered token and record the negative natural logarithm of that chance. Repeat for each target and average the losses. A low probability for the observed token incurs a larger loss.",
    excerpt: "ngram_score",
  },
  classic_table: {
    title: "From a stream of IDs to a table",
    body: [
      "A table has one row per example and one column per measured fact, plus the answer. Here an example is a position in the text, and the answer is whether the next piece starts a word: its text begins with a space, tab or new line.",
      "The five columns look only at the pieces **before** the position: how many pieces since the last word start (up to 20), the previous piece's length in characters, and whether it starts a word, ends in a letter or ends in punctuation. A model that could see the next piece would be cheating, and its held-back score would mean nothing.",
      "Token IDs themselves are not used as numbers: an ID is a name, and a weight times a name is meaningless.",
    ].join("\n\n"),
    excerpt: "classic_table",
  },
  classic_logistic: {
    title: "Weights, a score and a chance",
    body: [
      "For one row: score = bias + Σ weight × standardised value. The chance of yes is 1 ÷ (1 + e^(−score)), so a score of 0 is 50%, a large positive score is near 100% and a large negative one near 0%.",
      "The log loss of a row is −ln(the chance given to the actual answer). Its gradient with respect to the score is simply chance − answer, so each step changes every weight by −learning rate × the average of (chance − answer) × that column's standardised value.",
      "Try a count model fitted on a byte-pair tokeniser: the previous piece's length then varies and gets a weight; with a character tokeniser every piece is one character long, the column never varies, and its weight stays 0.",
    ].join("\n\n"),
    excerpt: "classic_logistic",
  },
  classic_tree: {
    title: "Choosing each question",
    body: [
      "At a box with n rows, p of them yes, predicting the share p ÷ n costs n × H nats of log loss in total, with H = −(s ln s + (1 − s) ln(1 − s)) and s = p ÷ n. Every cut of every column splits the box in two; the tree keeps the cut whose two sides together cost least, if that is less than before.",
      "A deeper tree fits the training rows more closely. Watch the held-back log loss as you change the depth: when it stops improving, the extra questions are learning accidents of the training text.",
    ].join("\n\n"),
    excerpt: "classic_tree",
  },
  classic_boosting: {
    title: "Each tree fixes what is still wrong",
    body: [
      "Boosting keeps a score per row. Round by round: turn scores into chances, compute answer − chance for every row (how wrong it is, and in which direction), grow a small regression tree that groups rows with similar misses, and add a shrunken leaf number to each row's score.",
      "The leaf number Σ(answer − chance) ÷ Σ chance × (1 − chance) is one Newton step: the gradient divided by the curvature of the log loss. Shrinking it by the learning rate means many small corrections instead of a few large ones.",
    ].join("\n\n"),
    excerpt: "classic_boosting",
  },
  classic_compare: {
    title: "A fair comparison",
    body: [
      "Every model is scored on the same held-back positions, with the same answers and the same log loss, so the numbers can be compared. The classic models see five numbers about the preceding pieces; the count model sees the last one or two pieces by ID; the GPT sees up to its whole context by ID.",
      "The count model and the GPT were trained to predict the next piece out of the whole vocabulary, not this yes-or-no question. Adding up the chances they give every word-start piece turns their prediction into an answer to it, without retraining them.",
    ].join("\n\n"),
    excerpt: "classic_ngram_word_start",
  },
  classic_kmeans: {
    title: "Assign, move, repeat",
    body: [
      "Start: k centres chosen among the rows, the first at random (seed 0) and each next with chance in proportion to its squared distance from the centres so far. Then repeat: give every row to its nearest centre, move every centre to the mean of its rows. Stop when no row changes centre.",
      "Inertia, the sum of squared distances to the centres, can only go down from one round to the next, so the loop always ends; but it ends at a local best that depends on the start.",
    ].join("\n\n"),
    excerpt: "classic_kmeans",
  },
  classic_linear: {
    title: "The line with the smallest squared misses",
    body: [
      "Put a column of ones in front of the features to make X, so the bias is a weight like the others. The weights w that make Σ(prediction − measured)² smallest satisfy XᵀX w = Xᵀy: three equations in three unknowns here, solved exactly.",
      "If one column is a copy of another, or never changes, many answers fit equally well and the lab refuses to pick one.",
    ].join("\n\n"),
    excerpt: "classic_linear",
  },
  model_tree_adapter: {
    title: "An adapter: a frozen weight plus B times A",
    body: [
      "For each adapted layer the base weight W0, a matrix with O rows and I columns, is frozen: the optimiser is never given it. Two new matrices are learned instead: A with R rows and I columns, and B with O rows and R columns, where R is the rank you chose. The layer's output becomes W0 x + B (A x).",
      "A starts as small random numbers and B as zeros, so B A is zero and the adapted model starts exactly equal to the base. The scale alpha ÷ R is 1 here, because alpha is set to the rank, as in the LoRA paper (Hu et al., 2021).",
      "Only the adapter's numbers are saved. To run the adapted model you need the base file and the adapter file together.",
    ].join("\n\n"),
    excerpt: "lora_layer",
  },
  model_tree_merge: {
    title: "Folding the adapter in: W = W0 + B A",
    body: [
      "B A is worked out once for each adapted layer, a full O × I matrix, and added to that layer's weight. The result has the same shape as before, so it loads into an ordinary GPT and runs without any adapter.",
      "The merged model and the base-plus-adapter model add the same numbers in a different order, so their scores can differ by rounding only. The lab checks that on the held-back windows against a tolerance fixed before measuring.",
    ].join("\n\n"),
    excerpt: "lora_merge",
  },
  model_tree_average: {
    title: "Averaging two fine-tunes of one base",
    body: [
      "Every number of the new model is the mean of the same number in two models: (W1 + W2) ÷ 2. The two here are the full fine-tune and the merged adapter model.",
      "Both started from the same base weights, so a weight in one place does the same job in both. Two models trained from different random starts need not line up like this, and their average may not work at all. Whether the average is better than either parent is measured, not assumed.",
    ].join("\n\n"),
    excerpt: "weight_average",
  },
  model_tree_quantise: {
    title: "Affine quantisation, one row at a time",
    body: [
      "For each row of a matrix: find its lowest and highest value (stretched so the range includes 0), split that range into 2^bits − 1 equal steps, and store each weight as the number of its nearest step. Keep the step size (the scale) and the step that stands for 0 (the zero point).",
      "To use the weights, each stored number q comes back as (q − zero point) × scale. The difference from the original is the rounding error: at most half a step, because each weight goes to its nearest level. 4 bits have 16 times fewer levels than 8 bits, so each step is 17 times wider (255 steps against 15).",
    ].join("\n\n"),
    excerpt: "quantise_affine",
  },
  training_loop: {
    title: "One training step, repeated",
    body: [
      "Imagine covering the **t** in **cat**. A model that reads one letter at a time can use **ca** to guess what comes next. Uncover the letter and you have something to learn from.",
      "1. **Gather examples.** A batch is a group of short stretches of the training text. Each place in each stretch has an answer, the token that follows it in the text.",
      "2. **Make the guesses.** The model gives each possible next token a score. The less chance its scores give the actual next token, the larger the penalty. The average penalty for the batch is its loss.",
      "3. **Work backwards.** Calculate how a tiny change to each weight would affect this loss. These sensitivities are the gradients.",
      "4. **Adjust the weights.** The optimiser, AdamW, uses the current gradients and its history to update the model’s numbers. The learning rate controls the size of the update. This finishes one step. The next batch uses the updated weights.",
      "Each step's loss is measured on the batch it used and can jump as the examples change. At each evaluation the lab averages the loss over 20 batches from each split, writes a sample and records weight and gradient statistics.",
      "Try the Tiny preset first. Compare two runs with the same text and seed, changing one setting. Use the measured time and validation loss to see what changed.",
    ].join("\n\n"),
    excerpt: "training_step",
  },
  loss: {
    title: "The loss, and how to read its curve",
    body: [
      "Suppose the text is **cat** and the model reads one letter at a time. After **ca**, the answer in this example is **t**. How much chance did the model give that letter before it saw the answer?",
      "Imagine two guesses. One gives **t** a **50%** chance. The other gives it just **1%**, putting almost all its confidence elsewhere. The second guess gets a much larger penalty. Giving the actual letter a 100% chance would earn the smallest possible penalty, zero.",
      "The lab does this at each place in a group of text examples, called a **batch**. The **loss** is the average of those penalties. Even if the most likely letter stays the same, its chance can change, so counting wrong guesses gives a different measurement. During training the lab adjusts the model’s weights, the numbers it uses to make the next batch of guesses.",
      "**The dashed line** shows what happens if every possible token gets an equal chance. A loss below that line beats that simple guess on these examples. A fresh model can start above or below the line.",
      "**Three lines:** the faint one is each update's loss on that step's batch. The other two average 20 batches from the training split and 20 from the held-back validation split. The sampled windows are the same at each evaluation of the run.",
      "**Reading them together:**",
      "- Both falling: the measured predictions improved on the practice text and the held-back windows. Check how representative those windows are of the text you want to predict.",
      "- Training loss falling while validation loss rises: check for overfitting by repeating on suitable held-back text. Repeated phrases can occur in both splits.",
      "- Both flat: compare a longer run or a different learning rate with the same starting settings and data.",
      "- A jump shows a higher measured loss. Compare the per-step batch readings with the repeated evaluation windows before changing the setup.",
      "Read the loss beside samples from the same run. Loss scores the probability of known next tokens. To test whether a response is correct or useful, define and measure that separately.",
      "**How the penalty is calculated.** The rule is called cross-entropy. For the actual next token’s chance `p`, its penalty is `−ln(p)`. Here `ln` means natural logarithm. For 50% the penalty is `−ln(0.5) ≈ 0.69`, and for 1% it is `−ln(0.01) ≈ 4.61`. Average over all the token positions in the batch. With a vocabulary of `V` tokens, equal chances give `ln(V)`. A loss of 1.5 corresponds to a uniform choice among about 4.5 possibilities.",
      "Try the log scale: early on the loss falls fast and late changes are small; on a log scale the late part is easier to see.",
    ].join("\n\n"),
    excerpt: "loss",
  },
  learning_rate: {
    title: "The learning rate: how big each step is",
    body: [
      "The learning rate scales the step calculated by the optimiser. The lab changes it over the run in two parts.",
      "- **Warm-up.** With a positive warm-up length, step `s` uses `rate × s / warmup_steps` until the configured rate is reached. The first updates use a smaller rate while AdamW's running averages have little history.",
      "- **Decay.** With steps remaining after warm-up, the schedule follows half a cosine down to a tenth of the configured rate by the last step.",
      "AdamW keeps running averages of each weight's gradients and squared gradients. After correcting for their zero start, it divides the first average by the square root of the second plus a small constant. If the gradients have similar size and sign over both averages, and the constant is small beside that size, the adaptive part can be close to the learning rate. Changing gradient sizes or signs can change that ratio. Weight decay is a separate change for the matrices and embedding tables.",
      "Try the guided experiments that vary the learning rate. Compare the loss curves and record where the same rate helps, stalls or becomes unstable under those settings.",
    ].join("\n\n"),
    excerpt: "lr_schedule",
  },
  gradients: {
    title: "Gradients, clipping, and the weights' spread",
    body: [
      "A weight's *gradient* says how much the loss would change if that weight changed a little. `loss.backward()` works it out for every weight at once.",
      "**Gradient norm** is the size of all gradients together, the square root of the sum of their squares. The chart shows it *before clipping*. Above a positive limit `grad_clip`, the lab multiplies each gradient by `grad_clip / (norm + 0.000001)` before AdamW uses it. A zero limit leaves the gradients as they are. Clipping can reduce the influence of a large gradient on AdamW's running averages. The update also depends on previous gradients and weight decay. A spike measures a large norm at that step. Look at the loss and the batch separately to investigate a cause.",
      "**Per-layer norms** come from the most recent update at each evaluation. The weight norm is the size of that parameter tensor. Its gradient norm is measured after clipping. Weight decay pulls parameter tensors with two or more dimensions towards zero. One-dimensional tensors such as biases and layer-norm scales have zero decay here. Compare the same tensor across evaluations to see how those measured sizes changed.",
      "**The histograms** display the spread of values in a parameter tensor or its gradient. At initialisation many weights are drawn from a narrow distribution centred on zero. Layer-norm scales start at 1 and biases at 0. A single bar can represent identical values. Check the displayed range when comparing the shapes of histograms.",
      "Try choosing `tok_emb.weight` and moving through the evaluations. Compare the weight and gradient histograms and their ranges for the same table.",
    ].join("\n\n"),
    excerpt: "training_step",
  },
  checkpoints: {
    title: "Evaluations and checkpoints",
    body: [
      "Two things happen every so often during a run.",
      "**An evaluation** (every `eval_interval` steps, and at the last step) measures the model without changing it. It averages the loss over 20 batches of each split; the batches are cut from the same windows at every evaluation, so the points are fair to compare. It writes a sample: 200 tokens continuing the sample prompt, at temperature 0.8, with the same random seed each time, so samples differ only because the model has changed. And it records every parameter tensor's size and spread. Use the slider by the sample to watch the text go from random characters to something with the look of the training text.",
      "**A checkpoint** (every `checkpoint_interval` steps, at the last step, and when the run is stopped) saves the model's weights, the optimiser's running averages, the step it got to and where the random batches had got to. Explore and Chat open a checkpoint to look inside the model at that step or to talk to it.",
      "A run that stopped early, failed, or was cut off when the lab stopped can *carry on* from its last checkpoint. Steps after that checkpoint are dropped from its record and taken again, drawing the same batches an unbroken run would have drawn. A run with no checkpoint starts again from step 0.",
      "Try opening an early checkpoint and a late one in Explore with the same prompt, and compare the odds they give the next token.",
    ].join("\n\n"),
    excerpt: "evaluate",
  },
  bottlenecks: {
    title: "Which part of a step took the time?",
    body: [
      "A training step turns examples of text into an adjustment to the model. Timing puts a clock around each part. A large band means that part took a large share of the measured time. A small band leaves little time to save there in this run.",
      "A millisecond is a thousandth of a second. For each group the lab divides the seconds for a phase by the number of completed steps, then multiplies by 1,000. A checkpoint saved once in that group contributes a little to its average per step. Its share is the seconds spent saving divided by the group's total active seconds.",
      "Open a timed run and move the slider to a group containing a checkpoint. Find its saving time in the table. Move to the previous group and compare. A change in the total bar height can come from evaluation or saving even when the model's predictions take the same time.",
      "To test storage, keep the text, model, seed and checkpoint folder fixed. Train twice with the token files in two locations and compare the batch preparation time per step. A small split is read into memory once before the measured steps. A large split uses a memory map. Recently accessed parts may already be in the computer's memory. Repeating the test can change the result.",
      "For the batches used to update the weights, the batch builder asks for both the inputs and their next-token targets. Logical bytes count both requests at the token file's stored width. Evaluation reads are timed separately with the rest of the evaluation and are excluded from the byte count and read rate. The operating system can reuse the same bytes. These counts cannot tell how many bytes crossed a network or reached a disk.",
    ].join("\n\n"),
    excerpt: "get_batch",
  },
  hardware: {
    title: "What the hardware is doing",
    body: [
      "While a run trains, the lab takes a reading of the machine every two seconds, and once more when the run ends, and keeps it with the run, in `hardware.jsonl` in the run's folder. The readings are taken on a thread of their own, which reads only the step the run has got to; the training loop does not know they are taken. Measured here, on a CPU machine with no `nvidia-smi`, a reading took well under a thousandth of a second: far below 1% of the two seconds between readings. On an NVIDIA card each reading may also start the `nvidia-smi` program (at most once every two seconds); what that costs was not measured here.",
      "**Speed** is tokens learnt from per second: batch size × context length, divided by the time the step took. Evaluations and saving checkpoints are not counted in it. The mean speed in the figures is all the tokens over all the step time.",
      "**Session time** includes pauses while the worker held the run. A session interrupted by an unexpected shutdown can contribute only the time the lab recorded. The figure then gives a lower bound, or says the time is unavailable. Time between sessions is excluded.",
      "**Processor** is the share of the machine's processor time the lab's process used since the reading before: 100% means every one of its *hardware threads* busy all the time. Many processors run two hardware threads on each physical core, so they have twice as many hardware threads as cores. PyTorch does its sums on as many threads as the lab gives it, which is half the hardware threads unless `MODELLAB_THREADS` says otherwise, so a run that keeps every one of them busy shows about 50%, not 100%. The page says what 100% is on your machine. **Process threads, all told** counts every thread of the lab's process (the server's, the event stream's and the hardware reader's as well as PyTorch's); **PyTorch compute threads** is the number doing the sums. PyTorch splits a big sum across its threads; a small model's sums are too small to split well, so it may leave many of them waiting.",
      "**Memory** is what the lab's process holds in RAM, beside how much of the machine's memory is in use and its total. A large part of the process is PyTorch and the lab's server themselves, there before any model is built. A model being trained needs, for every parameter, 4 bytes for the weight (a 32-bit float), 4 for its gradient and 8 for AdamW's two running averages: 16 bytes a parameter. On top of that come the *activations*: the forward pass keeps what every layer computed, for backpropagation to use, several `(B, T, C)` tensors a layer and the attention weights, `(B, H, T, T)`. They grow with the batch size and the context length (the attention ones with the context length squared), not with the parameter count, so for the small models here they can outweigh the weights and optimiser together. A smaller batch or a shorter context is the quickest way to need less.",
      "**GPU memory**, where the run uses a GPU, is what the model's tensors hold on the device and what is set aside for the lab: PyTorch keeps memory it has freed, to use again without asking the driver, so what is set aside is above what is held. On a Mac (`mps`) the GPU has no memory of its own: it shares the machine's, so its use shows in the machine's memory too, and the total drawn is what Apple's Metal recommends one program use at most.",
      "**How busy the GPU was** comes from NVIDIA's `nvidia-smi` program, with the card's temperature: the share of the time in which the card was running any work. PyTorch has no way to ask how busy Apple's GPU is, so on a Mac the lab shows its memory only and says so, rather than guess. macOS itself shows it: open Activity Monitor and choose Window → GPU History while a run trains.",
      "**Why a small model is not faster on a GPU.** Every step is a long series of separate sums: a matrix product, an addition, a softmax, each launched on its own. On a GPU each one has to be sent to the card, and the card waits for the next; for a small model, each sum is over in less time than sending it takes, so the time goes in the sending and in copying the batch across, not in the arithmetic. A GPU pays off when each sum is big enough to keep its many cores busy. That is why \"auto\" picks the CPU for a model of under a million parameters. Try one run on each device with the same settings, and compare their speed.",
      "**Why the GPU can be little used while training is slow.** The card waits whenever the work it needs is somewhere else: the processor deciding what to launch next, the batch being cut from the text on the CPU and copied across, an evaluation writing its sample one token at a time, a checkpoint being written to disk. Busy is also not full: the figure counts time in which any work at all was running, so one small sum keeps it high while most of the card's cores do nothing.",
      "**Run size** is measured at the start, every 30 seconds and when the run ends. For a run saving weights on a second drive it combines the local run records with the recorded sizes of its checkpoints and snapshots there. **Free disk** is the available space on the drive chosen for checkpoints and snapshots. Once it knows a checkpoint’s size, the lab warns when the free space falls below three checkpoints. Below two, it requests a stop and the GPT tries to save any unsaved steps. The run lists the checkpoints that actually reached disk. After a low-space stop, queued runs wait until a run is started or carried on, or the lab restarts.",
      "The peaks are the highest of the readings, every two seconds, so a briefer peak between two of them is missed. Teams training large models watch the same kinds of numbers beside their loss curves, in tools such as TensorBoard and Weights & Biases.",
    ].join("\n\n"),
    excerpt: "hardware_sample",
  },
  break_it: {
    title: "Break it: a model with one part left out",
    body: [
      "Every part of the model is there for a reason, and the quickest way to see the reason is to train without it. Each switch under **Break it** builds the model without one part; every other setting stays as the form has it. Compare the run with one that has every part (a guided experiment trains both for you) and the difference is that part's work, give or take chance: at Tiny size on the built-in sample, the seed alone moves the final validation loss by a few hundredths.",
      "Each switch is one plain `if` in the model's code (`model/gpt.py`), where it builds the part:",
      "- **No position embeddings:** there is no position table, so a token enters the first block as its embedding alone, `(T, C)`, with nothing added to say where it is.",
      "- **No causal mask:** attention's scores `(T, T)` are not masked above the diagonal, so each token can attend to the tokens after it, the very token it is asked to predict among them.",
      "- **No residual connections:** each layer's output replaces the stream (`x = attn_out`) instead of being added to it (`x = x + attn_out`).",
      "- **No layer norm:** the two layer norms in each block and the final one pass their input on unchanged.",
      "- **No MLP:** each block is attention alone; it has no feed-forward layer, which in a full block has `8C² + 5C` of the block's `12C² + 13C` parameters.",
      "- **No weight tying:** the output projection gets its own `V × C` weights instead of reusing the token embedding table.",
      "What each switch says to look for is what happened when it was measured: Tiny size, the built-in sample with the character tokeniser, three seeds, unless the switch says otherwise (no residual connections was measured with six layers, no layer norm at twice Tiny's learning rate). Some of the textbook effects did not show at this size, and the text says so: without layer norm the model learned more slowly but did not break down, and untying the weights changed the loss no more than the seed does. On your own dataset and settings the numbers will differ.",
      "A run with any part left out is marked as built with parts removed, on its page and in the list of runs. Some views need the part: a model without MLPs has no neurons to show, one without residual connections has no running sum to split into its parts, and one without the causal mask has no meaningful surprise. Those views say so in their place.",
    ].join("\n\n"),
    excerpt: "block",
  },
  snapshots: {
    title: "Snapshots, checkpoints and the disk",
    body: [
      "A **checkpoint** keeps the weights, the optimiser state, the step and where the random batches had got to. A **snapshot** keeps the weights for inspection. Explore, Chat and the timeline open either saved state. Continue and One step use full checkpoints for the optimiser and batch state.",
      "**Snapshot every** `N` saves a snapshot at every multiple of `N`, except where a checkpoint is saved anyway (every multiple of **Save every**, and the last step): that checkpoint holds the same weights. 0 saves none. **About 20 across the run** sets `N` to the training steps divided by 20, rounded down, and at least 1: 500 steps gives 25. That is about 20 frames for watching the model change, a few fewer where checkpoints fall on the same steps.",
      "**Save starting weights** adds a full checkpoint at step 0, before the first update. AdamW's running averages are still empty. Open step 0 in Explore to see the starting model with the run's fitted tokeniser, then use the same prompt at a later checkpoint to see what changed.",
      "**The disk.** Each stored weight takes 4 bytes. A checkpoint after an update also holds two AdamW averages per updated weight, about 12 bytes per weight in all. The starting checkpoint also stores the settings and the state that lets training begin from here. A tied output projection shares the embedding's numbers, which are saved once. The estimate includes the saved tokeniser and file overhead.",
      "Try a run with about 20 snapshots, then open the earliest and the latest in Explore with the same prompt.",
    ].join("\n\n"),
  },
  experiments: {
    title: "Guided experiments: change one thing, train both",
    body: [
      "An experiment is two runs that differ in one thing: a **baseline** and a **variant**. Both start from the Tiny preset and the form's defaults (500 steps, seed 0), with the experiment's change on top, and train on the dataset and tokeniser you choose. Both use the same seed, so the difference between them is the change's, give or take what chance alone can do: at this size, a few hundredths on the final validation loss.",
      "**Run both** creates the two runs and queues them, the baseline first: with nothing else training, the baseline starts at once and the variant follows it. Both carry the experiment's name, and the experiment's page compares their losses and samples.",
      "The model and training-setting experiments have a reference measurement. **What to look for** is the difference to compare. **What happened when this was run** is the record: both runs as set here, on the built-in sample with the character tokeniser (57 characters), for seeds 0, 1 and 2. The numbers are the mean over the three seeds, with the lowest and highest in brackets; the line under them is the difference that held in all three. On another dataset or tokeniser the numbers will differ.",
      "Where the textbook effect did not appear at this size, the entry says what did instead: without layer norm the model learned more slowly but did not break down; a context of 8 tokens, with as many tokens a step, ended about the same as a context of 64, slightly lower (1.86 against 1.89); untying the weights made no more difference than the seed. An explanation the runs did not test is marked as such.",
      "The reference measurements are in `docs/experiments.md`. The storage experiment measures the two folders you choose. Compare its own recorded intervals, device and completed steps.",
    ].join("\n\n"),
  },
  compare_runs: {
    title: "Comparing runs",
    body: [
      "Each run's losses are drawn on one chart, from its evaluations: the **validation loss** on held-back text and the **training loss** on practice text. The ordinary trainer averages 20 batches of each split using fixed evaluation windows. Other laboratories or recorded experiments can use a different measurement, so check the saved evaluation details. A lower validation loss means better next-token predictions on that particular evaluation, when the data, tokeniser and measurement are comparable. A widening gap can suggest overfitting; it does not by itself prove the model memorised a passage.",
      "**By step or by tokens seen.** A step learns from one batch: batch size × context length tokens (32 × 64 = 2,048 in the Tiny preset). Two runs with different batches take steps of different sizes, so lining them up by step is unfair to the one with the smaller batch; by tokens seen, each point is placed by how much text the run had read.",
      "**Only the settings that differ** are listed, so the reason for a difference is in that short table. A setting a run leaves out (one made before the setting existed) counts as its default. Trained again with the same settings and seed (on the CPU, with the same PyTorch and number of threads), a run comes out exactly the same. Between runs that differ in a setting, a difference of a few hundredths may still be chance: at this size, changing the seed alone moves the final validation loss that much.",
      "**What each run trained on** is recorded when it starts: the dataset's fingerprint (a hash of its text, split and cleaned as it was), the tokeniser's file and how windows were drawn. Runs on different data are measured on different validation text, so their losses are not directly comparable. Runs with different tokenisers measure loss per token, and a token is a different amount of text in each: a byte-pair token is often a whole word, a character token one letter. To compare those, the loss per token has to be turned into a loss per character (multiplied by the tokens per character of the validation text), which the lab does not yet work out for a run.",
      "**Samples** are shown at the evaluation of each run nearest the step you choose, so two runs evaluated at different steps can still be read side by side. Every sample is 200 tokens at temperature 0.8 from the same fixed seed, so two runs given the same prompt write differently only because their models differ.",
    ].join("\n\n"),
  },
  one_step_batch: {
    title: "The batch: windows of text, shifted by one",
    body: [
      "This page takes real training steps of this run, the loop's own `training_step`, and stops between its halves to show the numbers. It works on the CPU, on a copy of the model in memory: nothing is written to the run, and its checkpoints are left as they are.",
      "`get_batch` cuts `batch_size` windows of `block_size` tokens out of the training split's token ids. Each starts at a random place (for a run that samples in epochs, at the next places in its shuffled order). The **inputs** are a window's tokens, `ids[start : start + T]`; the **targets** are the same text one token further on, `ids[start + 1 : start + 1 + T]`. So under every input is the token that really came next, and a window of `T` tokens is `T` guesses learnt from at once. Both are `(B, T)`: the batch size by the window length.",
      "Only the first four windows are shown here; the step learns from all `B` of them.",
      "**Which batch.** *The run's own next batch* is drawn from the batch generator saved in the checkpoint, so it is exactly the batch the run itself trained on at the next step (from fresh weights, the run's very first batch). The step is then the run's own step, number for number, unless the run had dropout (the numbers dropped here are not the ones the run dropped) or trained on a GPU (which rounds its arithmetic differently from the CPU used here); then it differs a little. The run records only the device of its last session, so unless its settings name the CPU, the page says it cannot be sure. A seed draws from a generator of its own instead, seeded with that number for the first step taken here and one more for each step after: batches the run did not train on at this point.",
      "Try reading a window's targets against its inputs: each target is the input beside it moved one place left.",
    ].join("\n\n"),
  },
  one_step_forward: {
    title: "Forward: the loss at every position",
    body: [
      "Pick one target token, the piece that actually came next in the text. Suppose a character model has seen **ca** and the target is **t**. Giving **t** a 50% chance earns a smaller penalty than giving it a 1% chance. Stronger shading marks a larger penalty. Choose a token to see the chance behind its shading.",
      "The average penalty for all the guesses in the batch is the step’s loss. The next part of training works backwards from this number to calculate how the weights affected it. The display shows up to four windows, so its visible examples can have a different average from the full batch.",
      "**The calculation.** At each position the model gives a raw score (a logit) to each possible next token. Softmax converts the scores into chances. Cross-entropy gives the target’s chance `p` a penalty of `−ln(p)`, where `ln` is the natural logarithm. For 50% that costs about 0.69, for 1% about 4.61, and for certainty about the correct answer exactly zero. To recover the chance from one token’s penalty, use `p = e^(−loss)`.",
      "There are `B` windows in the batch, `T` positions per window and `V` scores per position. The lab reshapes these into `B × T` rows of `V` scores and passes them to `F.cross_entropy`, which averages the penalties.",
      "For comparison, equal probabilities of `1 / V` score `ln V` everywhere. Fresh weights can produce a different loss. If the run uses dropout, the forward pass uses it too, so the forward loss can depend on which values were dropped.",
      "Try finding the positions that cost most: often the first letter of a new word, where many continuations are possible.",
    ].join("\n\n"),
  },
  one_step_backward: {
    title: "Backward: the gradient arriving at each layer",
    body: [
      "`loss.backward()` is backpropagation. Starting from the loss, the chain rule passes the gradient back through every operation of the forward pass, in reverse order: the output projection first, then the final layer norm, then each block from the last to the first (in each, the MLP before attention, which came first going forward), and the embeddings last. Afterwards each parameter tensor's `.grad` holds, for every one of its numbers, how much the loss would change per unit change of that number: a tensor of the same shape.",
      "The residual stream gives the gradient a short way back: each block adds its output to a running sum, so the loss's gradient reaches every block's output directly through the sums, as well as through the blocks after it.",
      "**The bars** are each tensor's gradient norm, the square root of the sum of its gradient's numbers squared, *before clipping*, listed from the output end back to the embeddings: the reverse of the order the model registers its parameters, which is the order the forward pass uses them. When the output projection is the token embedding table itself (tied weights, the default), that table is listed once, at the output end, and its gradient adds up both uses: scoring the next token and reading each input token in.",
      "**The total** is the norm of all the gradients as if they were one long list of numbers. It is the square root of the sum of every tensor's norm squared. When `grad_clip > 0` and the total exceeds that limit, `clip_gradients` multiplies all gradients by `grad_clip / (total + 0.000001)`. This preserves their direction and reduces their size. A limit of 0 switches clipping off.",
      "Clipping limits the gradient norm passed to AdamW. The update still combines the current gradient with earlier ones through its running averages. Compare the reported clipping factor with the actual change of the selected weight.",
      "Gradient sizes vary by tensor and need not shrink towards the input. In the measured *No residual connections* experiment, the first block's gradient fell below 0.00001 while the last block's stayed near 0.05. Inspect the full measured conditions in the experiment guide before comparing those values with your run.",
      "Try comparing a step from fresh weights with one from a late checkpoint: the total is usually larger at the start, and which tensors have the largest gradients changes.",
    ].join("\n\n"),
  },
  one_step_update: {
    title: "The update: AdamW, one weight worked through",
    body: [
      "After clipping, `optimiser.step()` moves every weight of the model. The optimiser is PyTorch's own `torch.optim.AdamW`, made by `make_optimiser` with PyTorch's defaults `β1 = 0.9`, `β2 = 0.999`, `ε = 1e−8`. Its arithmetic is in PyTorch, not in the lab's files; this page writes it out for one weight, with the numbers that weight really had. For a weight `w` with gradient `g` (after clipping), at its `t`-th update:",
      "1. **First moment** `m = β1 · m_before + (1 − β1) · g`: a running average of the weight's gradients, so a direction that keeps coming back builds up and one that flips about cancels out.",
      "2. **Second moment** `v = β2 · v_before + (1 − β2) · g²`: a running average of the squared gradients, the gradient's typical size.",
      "3. **Bias correction** `m̂ = m / (1 − β1^t)` and `v̂ = v / (1 − β2^t)`. Both averages start at 0, so early on they are too small; dividing by `1 − β^t` undoes that. At `t = 1` it gives `m̂ = g` and `v̂ = g²` exactly. It fades as `t` grows, the second more slowly: `1 − 0.999^t` is still only 0.63 at `t = 1000`.",
      "4. **Step** `lr · m̂ / (√v̂ + ε)`. This adaptive term is close to the learning rate in magnitude when the underlying gradients are similar in sign and size and `ε` is small beside `√v̂`. Earlier gradients and the two different averaging rates can change the ratio.",
      "5. **Weight decay** `w · lr · λ`. PyTorch first multiplies the weight by `1 − lr · λ`. This decay is applied directly to the weight, so it does not enter the two gradient averages.",
      "6. **New value** `w − w · lr · λ − step`.",
      "**Which weights decay.** `make_optimiser` puts the parameters with two or more dimensions in a group with `λ = weight_decay`: every weight matrix and both embedding tables (the token table is also the output projection). The one-dimensional ones, biases and layer-norm scales and shifts, get `λ = 0`. Many recipes also spare the embeddings; this code does not.",
      "**The learning rate** comes from `lr_at` for this step's number `s`. During warm-up (`s` below `warmup_steps`) it is `rate × s / warmup_steps`. After it, it falls along half a cosine from the rate to a tenth of it by the run's last step: `0.1 · rate + 0.9 · rate · shape`, where `shape = ½(1 + cos(π · p))`, `p = (s − w) / (steps − w)` and `w` is `warmup_steps`. `p` stops at 1, so a step beyond the run's last uses a tenth of the rate.",
      "`t` is how many updates the weight has had: from a checkpoint at step N it is N + 1, since every step updates every weight. From fresh weights it is 1 and both averages before are 0.",
      "**Checking it by hand.** Every number is rounded to six significant figures, and each line's result is worked out from the rounded numbers written on it, so a calculator gives the same figures. The model's own new value, computed in 32-bit floating point, is shown underneath; the rounding can make them differ in the last figure.",
      "Try *the weight with the largest gradient*, then a layer-norm scale (`ln_f.weight`, index 0) if the run uses layer norm. Compare its measured step and confirm its decay is zero.",
    ].join("\n\n"),
  },
  one_step_after: {
    title: "After: the same batch, measured again",
    body: [
      "After the update, the lab measures loss on the same batch in evaluation mode with dropout off and no gradient calculation. The difference tells you how much this update changed the loss on that batch.",
      "With dropout on, the loss before is also measured again with dropout off, so before and after are compared like with like; it then differs a little from the forward stage's loss, which had dropout on.",
      "The loss can fall or rise. The gradient measures a local slope at the old weights, and AdamW uses earlier gradients too. Compare both measured values for this batch, then use validation to check performance on held-back text.",
      "**Step again** takes one more step in memory from the previous step's weights. It uses the run's next batch or draws a batch with the next seed. The chart adds the before and after values for that batch. Comparing across steps also compares different batches.",
      "Try several steps from fresh weights and from a saved checkpoint. Compare before and after on each batch. Use the uniform reference `ln V` to put the measured losses in context.",
    ].join("\n\n"),
  },
  timeline: {
    title: "The timeline: one model at many steps",
    body: [
      "A run saves its weights now and then: a checkpoint every **Save every** steps and at the end, and a snapshot every **Snapshot every** steps. The *timeline* opens each saved step in turn and asks the same question of it, so the answers can be played in order: the same prompt, the same head, the same passage, only the weights changing.",
      "**Which steps.** Every step the run has saved, up to 60; a run with more is thinned evenly, keeping the first and the last. The server opens at most 12 a request, about a tenth of a second each on a Medium model, so the views fill in a dozen steps at a time and the scrubber moves through those already read. A step whose file is removed meanwhile, or will not load, is listed and passed over.",
      "**Attention.** At each saved step, the heatmap shows the attention row for the chosen layer, head and query position. The weights are shares that add up to 100%. Its entropy is `−Σ p ln p`, in nats. Putting all weight on one position gives 0. Equal shares over the `n` eligible positions give `ln n`, the dashed reference. With the causal mask on, only positions up to the query are eligible. Lower entropy shows a more concentrated row. Compare the actual attended positions across several prompts before proposing what a head does.",
      "**Surprise.** The saved model scores each token that has an available preceding input by the negative log of its assigned probability, `−ln p`. Their mean is the loss on those scored positions. The colour scale uses the same range for every step, up to the higher of the largest measured surprise and `ln V`. Try comparing the measured losses on the training passage and your own text.",
      "**The sample** is the one written at the evaluation nearest the step: 200 tokens continuing the sample prompt, at temperature 0.8 with the same seed each time, so they differ only because the model has.",
      "**What is real.** Every figure and colour shown at a step is that step's own, read from its file. Only the map's movement while playing is drawn rather than read (see the next topic).",
      "Try a run with about 20 snapshots, then play the attention of each head of the first layer in turn, and watch which entropies fall and which stay near the dashed line.",
    ].join("\n\n"),
    excerpt: "attention",
  },
  timeline_map: {
    title: "The map over time, and how far to trust it",
    body: [
      "Each frame is Explore's vocabulary map of that step. The token table `(V, C)` is centred and projected onto its two directions of widest spread (principal component analysis), giving `(V, 2)`. An axis can point the other way in another frame, and axes of nearly equal spread can swap. The lab turns or reflects each map to match one **reference** frame. It starts with the latest eligible saved step and can try earlier steps if a file is missing or unreadable. The same reference is used as more frames arrive.",
      "**Distances in the map.** The turn keeps every distance between points in the projection. Both axes are drawn to one scale so the plot keeps those proportions. Until all selected steps have been read, the plot's range can widen as frames arrive.",
      "**The fit.** Each frame's *fit* is `|X R - Ref|² / |Ref|²` over every token: 0 when the turned frame lands exactly on the reference, larger the further it is. It counts a difference in size as well as in shape and turn, since nothing is scaled: a frame with exactly the reference's shape at half its size scores `(1 - 0.5)² = 0.25`, and a tight cloud near the middle scores close to 1 whatever its shape. So a large fit says the frame is far from the reference, not why. Early frames are usually all three at once: still near their random start, smaller, and with their widest directions in a different plane of the `C`-dimensional space from the final map's, so where their points sit beside the final map means little. Watch the fit fall; once it is small the picture is comparable from frame to frame.",
      "**What two numbers hide.** The spread shown is the share of the table's variance the two axes hold, given for every frame. Whatever it leaves out is invisible here: two tokens close on the map can be far apart in the other `C - 2` directions, and the nearest neighbours in Explore, worked out on all `C` numbers, are the better guide.",
      "**Between frames.** While playing, the points glide from one frame to the next. The positions in between are drawn part-way, not read from the model, and the readout says so; when paused, or with reduced motion asked for, the map jumps straight to the step's own frame, which is real.",
      "Large vocabularies: the first 2,000 ids are drawn, as the readout says (a byte-pair tokeniser's first ids are its bytes and earliest merges). The turn and the fit use every token.",
      "The function below finds the rotation or reflection `R` that makes `|X R - Ref|²` smallest across all tokens. The projection that makes each input frame is `pca_points` in `server/modellab/inspect/service.py`.",
      "Try following a few tokens of the prompt (they are labelled) from the first frame to the last, and see at which step the fit falls and their places stop jumping about.",
    ].join("\n\n"),
    excerpt: "timeline_align",
  },
};
