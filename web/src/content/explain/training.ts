/**
 * The teaching text of Train and Runs: the training loop, its loss and learning rate,
 * gradients, checkpoints, the hardware, experiments, and one step in slow motion.
 * Loaded when a panel first asks for one of its topics (see `../explain.ts`).
 */

import type { ExplainEntry, TrainingTopic } from "../explain";

export const entries: Record<TrainingTopic, ExplainEntry> = {
  training_loop: {
    title: "One training step, repeated",
    body: [
      "Training is one small move made thousands of times. Each move is a *step*, and every step does the same four things:",
      "1. **Take a batch.** Cut `batch_size` random windows of `block_size` tokens out of the training text: inputs of shape `(B, T)`. The targets are the same windows moved one token along, so at every position the target is the token that really came next. One window of 64 tokens is 64 guesses to learn from.",
      "2. **Forward.** Run the inputs through the model to get a score for every token of the vocabulary at every position, `(B, T, V)`, and measure how wrong the guesses were: the *loss*, one number.",
      "3. **Backward.** `loss.backward()` works out, for every one of the model's numbers, which way and how strongly it should move to make the loss a little smaller: its *gradient*.",
      "4. **Update.** If the gradients are too big together they are shrunk (clipping), and then the optimiser, AdamW, moves every number a small step against its gradient. The learning rate sets the size of that step.",
      "Nothing else happens: no rules about spelling or words are given to the model. Everything it ends up knowing comes from repeating these four lines.",
      "Each step's loss is measured on one random batch, so it jumps about. Every `eval_interval` steps the lab *evaluates*: it averages the loss over 20 batches of each split, writes a sample and records every layer's weights and gradients. Those points are steadier.",
      "Try the tiny preset first: on a CPU it trains in about a minute. Then change one setting at a time and compare the runs.",
    ].join("\n\n"),
    excerpt: "training_step",
  },
  loss: {
    title: "The loss, and how to read its curve",
    body: [
      "The loss is *cross-entropy*: at every position, minus the natural log of the probability the model gave to the token that really came next, averaged over all `B × T` positions of the batch. A model that is sure and right scores 0. Giving the right token a probability of 0.5 costs `-ln 0.5 ≈ 0.69`; a probability of 0.01 costs `4.6`.",
      "**The dashed line** is `ln V`, where `V` is the vocabulary size: the loss of a model that knows nothing and spreads its probability evenly, `1 / V` per token. A new model starts there, because its weights are small random numbers and every token's score comes out nearly the same. Falling below the line means the model has learnt something. `e` to the power of the loss is how many tokens it is, in effect, still choosing between: a loss of 1.5 is like a fair choice among about 4.5.",
      "**Three lines:** the faint one is each step's loss on its own random batch, so it is noisy. The two with dots come from the evaluations, 20 batches of each split averaged: the *training* loss on windows of the text the model trains on, and the *validation* loss on text it never trains on.",
      "**Reading them together:**",
      "- Both falling: the model is learning patterns that hold beyond the text it trains on.",
      "- Training loss falling but validation loss flat or rising: the model has started to learn its training text by heart (*overfitting*). More steps make it worse; more text, more dropout or a smaller model help.",
      "- Both flat and high: the steps are too small, the model too small, or the run too short.",
      "- Jumping about or shooting up: the learning rate is too high.",
      "**What to expect from a model this small:** with a character tokeniser (a vocabulary of 50 to 100 characters, so a start of about 4 to 4.6), the tiny preset gets to around 2 in a few hundred steps. That is enough for spaces between word-like groups, common short words and line breaks; spelling and then common phrases come with a bigger model and more steps. The sample's sense never catches up: it learns the look of the text, not what it means.",
      "Try the log scale: early on the loss falls fast and late changes are small; on a log scale the late part is easier to see.",
    ].join("\n\n"),
    excerpt: "loss",
  },
  learning_rate: {
    title: "The learning rate: how big each step is",
    body: [
      "The optimiser moves every weight a little against its gradient; the learning rate sets how far. The lab changes it over the run, in two parts:",
      "- **Warm-up:** for the first `warmup_steps` steps it climbs in a straight line from 0 to the rate you set: step `s` uses `rate × s / warmup_steps`. At the start the weights are random, the gradients large and inconsistent, and AdamW has not yet seen enough of them to scale its steps well; big steps then can throw the model somewhere it never recovers from.",
      "- **Decay:** from there to the last step it falls along half a cosine wave to a tenth of the rate: flat at first, steepest in the middle, flat again at the end. Big steps make quick progress early; small steps near the end let the weights settle into a low point instead of bouncing around it.",
      "AdamW does not use the gradient as it is. For each weight it keeps a running average of its gradients and of their squares, and steps by the first divided by the square root of the second. So each weight moves about the learning rate's size whatever the size of its gradient, and the learning rate is close to how far a weight moves in one step.",
      "Try a run with ten times the learning rate: the loss falls faster at first, then jumps about or shoots up. A tenth of it: the loss falls very slowly.",
    ].join("\n\n"),
    excerpt: "lr_schedule",
  },
  gradients: {
    title: "Gradients, clipping, and the weights' spread",
    body: [
      "A weight's *gradient* says how much the loss would change if that weight changed a little. `loss.backward()` works it out for every weight at once.",
      "**Gradient norm** is the size of all the gradients together, as if they were one long list of numbers: the square root of the sum of every gradient squared. The chart shows it *before clipping*. If it is above the clipping limit (`grad_clip`, the dashed line), every gradient is scaled by `grad_clip / norm` before the optimiser sees it. Clipping shrinks the *gradient*, not the step. AdamW divides each weight's running average of gradients by the square root of its running average of squared gradients, so its step is about the learning rate's size however large the gradients are; if every step is clipped by a similar amount, the steps hardly change. What clipping does is cap one unusually large gradient, from a batch unlike the others, at the size of its neighbours, so that one batch cannot swamp the running averages and throw the weights off. Early in training the norm is usually large and falls; spikes later show batches the model found surprising.",
      "**Per-layer norms** come from each evaluation. The weight norm is the size of one parameter tensor (the square root of the sum of its numbers squared); it usually grows slowly as the model learns. Weight decay pulls the matrices and embedding tables (the parameters with two or more dimensions) a little towards zero at every step, which keeps them from growing without limit; biases and layer-norm scales and shifts are left alone, since pulling them to zero would fight their job. The gradient norm there is that tensor's gradient from the step the evaluation follows, *after* clipping. A gradient that falls to nothing in one layer means that layer has stopped learning; one that grows step after step means training is becoming unsteady.",
      "**The histograms** count the numbers in one tensor in 30 equal buckets from the smallest to the largest. At the start the weights are drawn from a narrow bell around 0 (a standard deviation of 0.02, or less for the projections back into the residual stream), layer norm scales are all 1 and biases all 0, so those are a single bar. As training goes on the bells widen and grow tails: the weights that matter are getting larger. Gradients are usually a tall narrow spike at 0 with long tails: most weights barely matter for one batch, a few matter a lot.",
      "Try choosing `tok_emb.weight` and moving through the evaluations: the token embeddings spread out as tokens that behave differently are pushed apart.",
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
  hardware: {
    title: "What the hardware is doing",
    body: [
      "While a run trains, the lab takes a reading of the machine every two seconds and keeps it with the run, in `hardware.jsonl` in the run's folder. The readings are taken on a thread of their own, which reads only the step the run has got to; the training loop does not know they are taken. Measured here, on a CPU machine with no `nvidia-smi`, a reading took well under a thousandth of a second: far below 1% of the two seconds between readings. On an NVIDIA card each reading may also start the `nvidia-smi` program (at most once every two seconds); what that costs was not measured here.",
      "**Speed** is tokens learnt from per second: batch size × context length, divided by the time the step took. Evaluations and saving checkpoints are not counted in it. The mean speed in the figures is all the tokens over all the step time.",
      "**Processor** is the share of the machine's processor time the lab's process used since the reading before: 100% means every one of its *hardware threads* busy all the time. Many processors run two hardware threads on each physical core, so they have twice as many hardware threads as cores. PyTorch does its sums on as many threads as the lab gives it, which is half the hardware threads unless `MODELLAB_THREADS` says otherwise, so a run that keeps every one of them busy shows about 50%, not 100%. The page says what 100% is on your machine. **Process threads, all told** counts every thread of the lab's process (the server's, the event stream's and the hardware reader's as well as PyTorch's); **PyTorch compute threads** is the number doing the sums. PyTorch splits a big sum across its threads; a small model's sums are too small to split well, so it may leave many of them waiting.",
      "**Memory** is what the lab's process holds in RAM, beside how much of the machine's memory is in use and its total. A large part of the process is PyTorch and the lab's server themselves, there before any model is built. A model being trained needs, for every parameter, 4 bytes for the weight (a 32-bit float), 4 for its gradient and 8 for AdamW's two running averages: 16 bytes a parameter. On top of that come the *activations*: the forward pass keeps what every layer computed, for backpropagation to use, several `(B, T, C)` tensors a layer and the attention weights, `(B, H, T, T)`. They grow with the batch size and the context length (the attention ones with the context length squared), not with the parameter count, so for the small models here they can outweigh the weights and optimiser together. A smaller batch or a shorter context is the quickest way to need less.",
      "**GPU memory**, where the run uses a GPU, is what the model's tensors hold on the device and what is set aside for the lab: PyTorch keeps memory it has freed, to use again without asking the driver, so what is set aside is above what is held. On a Mac (`mps`) the GPU has no memory of its own: it shares the machine's, so its use shows in the machine's memory too, and the total drawn is what Apple's Metal recommends one program use at most.",
      "**How busy the GPU was** comes from NVIDIA's `nvidia-smi` program, with the card's temperature: the share of the time in which the card was running any work. PyTorch has no way to ask how busy Apple's GPU is, so on a Mac the lab shows its memory only and says so, rather than guess. macOS itself shows it: open Activity Monitor and choose Window → GPU History while a run trains.",
      "**Why a small model is not faster on a GPU.** Every step is a long series of separate sums: a matrix product, an addition, a softmax, each launched on its own. On a GPU each one has to be sent to the card, and the card waits for the next; for a small model, each sum is over in less time than sending it takes, so the time goes in the sending and in copying the batch across, not in the arithmetic. A GPU pays off when each sum is big enough to keep its many cores busy. That is why \"auto\" picks the CPU for a model of under a million parameters. Try one run on each device with the same settings, and compare their speed.",
      "**Why the GPU can be little used while training is slow.** The card waits whenever the work it needs is somewhere else: the processor deciding what to launch next, the batch being cut from the text on the CPU and copied across, an evaluation writing its sample one token at a time, a checkpoint being written to disk. Busy is also not full: the figure counts time in which any work at all was running, so one small sum keeps it high while most of the card's cores do nothing.",
      "**Disk** is what the run's folder holds, measured every 30 seconds (a checkpoint is about three times the weights, a snapshot about the weights once), and the free space on the disk that holds it. When less than three checkpoints' worth is free, the run page warns you, once; when less than two is, the lab stops the run as Stop would, so its last checkpoint is saved while it still fits with one to spare, and the runs waiting in the queue stay queued until you start or carry on a run again.",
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
      "A **checkpoint** holds everything training needs to carry on: the weights, AdamW's two running averages of every weight, the step, and where the random batches had got to. A **snapshot** holds the weights alone, so it is about a third of the size.",
      "Explore, Chat and the timeline open a snapshot just as they open a checkpoint. A run cannot carry on from a snapshot, and One step cannot start from one: both need the optimiser's averages, which a snapshot leaves out.",
      "**Snapshot every** `N` saves a snapshot at every multiple of `N`, except where a checkpoint is saved anyway (every multiple of **Save every**, and the last step): that checkpoint holds the same weights. 0 saves none. **About 20 across the run** sets `N` to the training steps divided by 20, rounded down, and at least 1: 500 steps gives 25. That is about 20 frames for watching the model change, a few fewer where checkpoints fall on the same steps.",
      "**The disk.** The weights are 32-bit floats, 4 bytes each, so a snapshot is about `4 × parameters` bytes and a checkpoint about `12 × parameters` (the weights and their two averages), each with a little more for the names of the tensors. A tied output projection shares the embedding's numbers, which are saved once. The estimate builds the model as the run will, counts the checkpoints and snapshots the run will save, and adds them up; checked against real files, it came within 0.2%. The metrics are left out: they are small beside these.",
      "Try a run with about 20 snapshots, then open the earliest and the latest in Explore with the same prompt.",
    ].join("\n\n"),
  },
  experiments: {
    title: "Guided experiments: change one thing, train both",
    body: [
      "An experiment is two runs that differ in one thing: a **baseline** and a **variant**. Both start from the Tiny preset and the form's defaults (500 steps, seed 0), with the experiment's change on top, and train on the dataset and tokeniser you choose. Both use the same seed, so the difference between them is the change's, give or take what chance alone can do: at this size, a few hundredths on the final validation loss.",
      "**Run both** creates the two runs and queues them, the baseline first: with nothing else training, the baseline starts at once and the variant follows it. Both carry the experiment's name, and the experiment's page compares their losses and samples.",
      "Each entry keeps two things apart. **What to look for** is the difference to compare. **What happened when this was run** is the record: both runs as set here, on the built-in sample with the character tokeniser (57 characters), for seeds 0, 1 and 2. The numbers are the mean over the three seeds, with the lowest and highest in brackets; the line under them is the difference that held in all three. On another dataset or tokeniser the numbers will differ.",
      "Where the textbook effect did not appear at this size, the entry says what did instead: without layer norm the model learned more slowly but did not break down; a context of 8 tokens, with as many tokens a step, ended about the same as a context of 64, slightly lower (1.86 against 1.89); untying the weights made no more difference than the seed. An explanation the runs did not test is marked as such.",
      "The full story of each experiment, and how to run the measurements again, is in `docs/experiments.md`.",
    ].join("\n\n"),
  },
  compare_runs: {
    title: "Comparing runs",
    body: [
      "Each run's losses are drawn on one chart, from its evaluations: the **validation loss** on text it never trains on, and the **training loss** on its own training text, each the average over 20 random batches of the run's own size, the same windows at every evaluation. A run whose validation loss ends lower predicts unseen text better. A gap that opens between a run's two lines is it learning its training text by heart.",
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
      "The inputs go through the model, which gives a score (a *logit*) for every token of the vocabulary at every position: `(B, T, V)`. At each position, softmax turns the scores into probabilities, and the loss there is minus the natural log of the probability given to the target: `−ln p(target)`. It is 0 when the model was sure and right, `−ln 0.5 ≈ 0.69` for a half chance, `−ln 0.01 ≈ 4.6` for a 1 in 100.",
      "The step's loss is the **average over every position** of the batch, all `B × T` of them: `F.cross_entropy` flattens the batch to `B × T` rows of `V` scores and takes the mean. That one number is where backpropagation starts. The four windows shown have an average of their own, which is close to the batch's loss but not the same, since the batch has more windows.",
      "**The shading** puts each position's loss on its target token: stronger colour is a higher loss, a worse guess. They are the same cross-entropies, before they were averaged. Choose a token to read its loss and the probability it stands for, `p = e^(−loss)`.",
      "For comparison, a model that knows nothing gives every token `1 / V` and scores `ln V` everywhere. A run with dropout has it on during this pass, as in training, so the forward loss depends a little on which numbers were dropped.",
      "Try finding the positions that cost most: often the first letter of a new word, where many continuations are possible.",
    ].join("\n\n"),
  },
  one_step_backward: {
    title: "Backward: the gradient arriving at each layer",
    body: [
      "`loss.backward()` is backpropagation. Starting from the loss, the chain rule passes the gradient back through every operation of the forward pass, in reverse order: the output projection first, then the final layer norm, then each block from the last to the first (in each, the MLP before attention, which came first going forward), and the embeddings last. Afterwards each parameter tensor's `.grad` holds, for every one of its numbers, how much the loss would change per unit change of that number: a tensor of the same shape.",
      "The residual stream gives the gradient a short way back: each block adds its output to a running sum, so the loss's gradient reaches every block's output directly through the sums, as well as through the blocks after it.",
      "**The bars** are each tensor's gradient norm, the square root of the sum of its gradient's numbers squared, *before clipping*, listed from the output end back to the embeddings: the reverse of the order the model registers its parameters, which is the order the forward pass uses them. When the output projection is the token embedding table itself (tied weights, the default), that table is listed once, at the output end, and its gradient adds up both uses: scoring the next token and reading each input token in.",
      "**The total** is the norm of all the gradients as if they were one long list of numbers: the square root of the sum of every tensor's norm squared. If it is over the clipping limit `grad_clip`, `clip_gradients` multiplies every gradient by `grad_clip / (total + 0.000001)` (the tiny addition only guards against dividing by zero): the direction is kept and the total comes down to the limit. Otherwise nothing changes; a limit of 0 switches clipping off. The page says which happened this step.",
      "Clipping shrinks the gradients, not AdamW's step much: AdamW divides by its running size of the gradients, so its steps are about the learning rate however big they were. What it stops is one unusually large gradient from swamping those running averages.",
      "Gradient sizes vary from tensor to tensor, and they need not shrink towards the input: thanks to the residual stream, the first block's can be as large as the last's or larger (in a Tiny run here, block 0's were larger than block 1's). What makes early layers' gradients small is taking the short way back away: in the guided experiment *No residual connections* (Train, Experiments), the first block's gradient fell below 0.00001 while the last block's stayed near 0.05, and the early layers hardly learnt.",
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
      "4. **Step** `lr · m̂ / (√v̂ + ε)`: the average gradient divided by its typical size, so each weight moves by about the learning rate when its gradients agree, and by less when they disagree, whatever their size.",
      "5. **Weight decay** `w · lr · λ`: PyTorch first multiplies the weight by `1 − lr · λ`, pulling it a little towards 0. This is AdamW's *decoupled* decay: it is not added to the gradient, so it never passes through `m` and `v` (adding `λ · w` to the gradient, as plain Adam with L2 regularisation does, would be rescaled by them). PyTorch multiplies `λ` by the whole learning rate; the paper that introduced AdamW multiplies it by the schedule's factor only, so the same `λ` decays far less here.",
      "6. **New value** `w − w · lr · λ − step`.",
      "**Which weights decay.** `make_optimiser` puts the parameters with two or more dimensions in a group with `λ = weight_decay`: every weight matrix and both embedding tables (the token table is also the output projection). The one-dimensional ones, biases and layer-norm scales and shifts, get `λ = 0`. Many recipes also spare the embeddings; this code does not.",
      "**The learning rate** comes from `lr_at` for this step's number `s`. During warm-up (`s` below `warmup_steps`) it is `rate × s / warmup_steps`. After it, it falls along half a cosine from the rate to a tenth of it by the run's last step: `0.1 · rate + 0.9 · rate · shape`, where `shape = ½(1 + cos(π · p))`, `p = (s − w) / (steps − w)` and `w` is `warmup_steps`. `p` stops at 1, so a step beyond the run's last uses a tenth of the rate.",
      "`t` is how many updates the weight has had: from a checkpoint at step N it is N + 1, since every step updates every weight. From fresh weights it is 1 and both averages before are 0.",
      "**Checking it by hand.** Every number is rounded to six significant figures, and each line's result is worked out from the rounded numbers written on it, so a calculator gives the same figures. The model's own new value, computed in 32-bit floating point, is shown underneath; the rounding can make them differ in the last figure.",
      "Try *the weight with the largest gradient*, then a layer-norm scale (`ln_f.weight`, index 0): its decay is 0, and its step is still on the scale of the learning rate.",
    ].join("\n\n"),
  },
  one_step_after: {
    title: "After: the same batch, measured again",
    body: [
      "Once every weight has moved, the same batch goes through the model again, in evaluation mode: dropout off and no gradients, as an evaluation measures. The fall from before to after is what this one update did on this batch.",
      "With dropout on, the loss before is also measured again with dropout off, so before and after are compared like with like; it then differs a little from the forward stage's loss, which had dropout on.",
      "It usually falls, since every weight moved the way its gradient said lowers this batch's loss. It can rise: the gradient says which way is downhill only right where the weights were, and a step of the learning rate's size can overshoot; AdamW's averages also carry direction from earlier batches. A fall on this batch is not a fall on all text: training works because, over many steps, what lowers one batch's loss tends to lower the others' too.",
      "**Step again** takes one more step from the weights the last step left, in memory, on the next batch (the run's following batch, or the next seed), and the chart gains a point. Each step's before and after are on its own batch, so the line jumps between steps as well as falling within them.",
      "Try ten steps from fresh weights: the loss starts near `ln V` and falls fast. From a late checkpoint each step's fall is small.",
    ].join("\n\n"),
  },
};
