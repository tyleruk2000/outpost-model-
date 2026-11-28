/**
 * The teaching text: what each screen shows, in plain words down to the arithmetic,
 * and which excerpt of the code does it.
 *
 * Every screen shows one or more topics with `<ExplainPanel topic="…" />`. Later
 * screens add their topics here: add the name to `ExplainTopic` and an entry to
 * `explain`; TypeScript then refuses a panel for a topic that has no text. An
 * `excerpt` must be a name the server lists in `source/excerpts.py` `TITLES`.
 *
 * Bodies are Markdown, of the small kind `components/Markdown.tsx` renders:
 * paragraphs, `-` and `1.` lists, `code`, **bold** and *emphasis*.
 */

import type { ExcerptName } from "../api/types";

export interface ExplainEntry {
  title: string;
  body: string;
  excerpt?: ExcerptName;
}

export type ExplainTopic =
  | "lab_overview"
  | "the_model"
  | "datasets"
  | "tokens_char"
  | "tokens_bpe"
  | "tokens_bpe_encode"
  | "training_loop"
  | "loss"
  | "learning_rate"
  | "gradients"
  | "checkpoints";

export const explain: Record<ExplainTopic, ExplainEntry> = {
  lab_overview: {
    title: "How the lab is laid out",
    body: [
      "The screens follow the path text takes on its way to becoming a model, in order:",
      "1. **Datasets**: text gathered from a folder, with the last tenth of each file held back to test on.",
      "2. **Tokenisers**: the text cut into *tokens*, the pieces the model reads, each given a number (its id).",
      "3. **Train**: a model's settings, and a training run started from them.",
      "4. **Runs**: the run as it trains, its loss falling step by step, and the checkpoints it saves.",
      "5. **Explore**: one checkpoint opened up, a prompt followed through every layer to the next-token odds.",
      "6. **Chat**: the model continuing a conversation, one token at a time.",
      "Every screen says what it shows and where in the code it happens.",
    ].join("\n\n"),
  },
  the_model: {
    title: "A transformer block",
    body: [
      "The model is a stack of identical *blocks*. Each block reads the *residual stream* `x`, one vector of width `C` per token, shape `(T, C)`, and adds two things to it:",
      "- **Attention** lets each token gather information from the tokens before it.",
      "- **The feed-forward layer** works on each token's vector on its own.",
      "Each is applied to a normalised copy of `x`, and its result is added back: `x = x + attn(ln_1(x))`, then `x = x + mlp(ln_2(x))`. Adding instead of replacing means every block refines what earlier blocks wrote, and the gradient has a straight path back through the sums during training.",
    ].join("\n\n"),
    excerpt: "block",
  },
  datasets: {
    title: "Training text, and the part held back",
    body: [
      "A dataset is the text a model learns from: every `.md` and `.txt` file under a folder, read as UTF-8 exactly as written. Markdown marks stay in, since headings, lists and links are part of what the model will learn to write. Files that are empty or not UTF-8 are skipped, and the dataset says why. The source folder is only ever read.",
      "Each file is cut in two. The first 90% goes to *training*, the text the model learns from. The last 10% (`int(len(text) * 0.1)` characters, from the end) goes to *validation*, text the model never trains on. Each side's pieces are joined with a blank line (`\"\\n\\n\"`), so the totals here are a little more than the files' sum.",
      "Why hold text back? Loss on the training text always falls with enough steps, even if the model only memorises it. Loss on validation text, from the same documents but passages the model has not seen, falls only while the model learns something that carries over. When training loss keeps falling and validation loss turns upwards, the model has started to memorise.",
      "What a small model can learn from this much text: spelling, common words and phrases, punctuation and line breaks, the shape of Markdown, the rhythm of the writing. What it cannot: facts it can be relied on for, reasoning, or answers to questions. Even a million characters (about a megabyte) is a speck beside the tens of gigabytes large models read, so expect text that looks like its source on the surface and wanders in meaning.",
      "Try making one dataset from the built-in sample and one from a whole folder, and compare their sizes; then, on Runs, watch how the gap between the two losses differs.",
    ].join("\n\n"),
    excerpt: "dataset_split",
  },
  tokens_char: {
    title: "One token per character",
    body: [
      "A model does not read letters; it reads numbers. A *tokeniser* cuts text into pieces called tokens and gives each distinct piece a number, its *id*. The character tokeniser is the simplest that works: every distinct character is a token.",
      "Training it just collects the characters in the dataset's training text and sorts them by Unicode code point, so digits sit together, then capitals, then lower-case letters. The first character gets id 1, the next id 2, and so on. Id 0 is kept for the *unknown token*, shown as `�`: any character never seen in training, such as an emoji typed into a prompt, or a character that only appears in the validation text.",
      "So the vocabulary size is the number of distinct characters plus one, from a few dozen for plain English prose to a couple of hundred once Markdown, accents and symbols come in, and a text of `T` characters becomes exactly `T` ids. The model has few ids to learn, but every word takes several tokens, so it has to learn spelling as well as language.",
      "Try typing a word with an accent or an emoji into the box: if the training text never had it, its box is marked unknown.",
    ].join("\n\n"),
    excerpt: "char_tokeniser",
  },
  tokens_bpe: {
    title: "Byte-pair encoding: learning which bytes go together",
    body: [
      "Byte-pair encoding (BPE) starts from bytes, not characters. Text is written as UTF-8, where each English letter is one byte and an accented letter or an emoji is two to four. The 256 possible bytes are ids 0 to 255, so BPE can represent any text at all and has no unknown token.",
      "Before counting, the text is cut into *chunks*: a run of non-space characters with at most one space in front (`\" the\"`, `\"cat,\"`), or a single whitespace character. Merges are learned only inside a chunk, so a token never spans two words.",
      "Training then repeats one step. Count every pair of neighbouring tokens in every chunk (a chunk that occurs 300 times counts 300 times). Take the most frequent pair; on a tie, the pair with the smaller ids. Give it the next free id, `256 + i` for merge number `i`, and replace the pair everywhere. Each step is a *merge*, and the list of merges, in the order they were learned, is the whole tokeniser.",
      "It stops when it has `vocab_size - 256` merges, or earlier if no pair occurs twice, so the vocabulary can come out smaller than asked for. Common words end up as one token; rare words as a few pieces; anything unusual as single bytes. Sequences are shorter than with characters, at the price of more ids for the model to learn.",
      "Try the merge replay: at 0 merges every byte is its own token; drag the slider and watch the earliest merges join frequent letter pairs and spaces, then whole common words.",
    ].join("\n\n"),
    excerpt: "bpe_train",
  },
  tokens_bpe_encode: {
    title: "Encoding new text with the merges",
    body: [
      "To encode text, the tokeniser cuts it into the same chunks as training did and turns each chunk into its UTF-8 bytes. Then, in each chunk, it finds the pair of neighbours that was learned *earliest*, merges every occurrence of it, and repeats until no learned pair is left. That gives the same tokens as applying every merge in learned order, but only looks at the pairs actually present.",
      "Pairs are merged reading left to right, so in `a a a` the pair `a a` is merged once, giving `aa a`: the middle `a` cannot belong to two tokens.",
      "Decoding joins the tokens' bytes and only then reads them as UTF-8, because one character can be split across tokens. A token holding part of a character is not text on its own, so it is shown as `�` and drawn with a dashed border here.",
      "Try a word that is not in the dataset: it falls apart into pieces that are.",
    ].join("\n\n"),
    excerpt: "bpe_encode",
  },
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
      "**Gradient norm** is the size of all the gradients together, as if they were one long list of numbers: the square root of the sum of every gradient squared. The chart shows it *before clipping*. If it is above the clipping limit (`grad_clip`, the dashed line), every gradient is scaled by `grad_clip / norm`, so the step keeps its direction but not its size. One odd batch then cannot undo what has been learnt. Early in training the norm is usually large and falls; spikes later show batches the model found surprising. A norm clipped at nearly every step means the steps are smaller than the learning rate suggests.",
      "**Per-layer norms** come from each evaluation. The weight norm is the size of one parameter tensor (the square root of the sum of its numbers squared); it usually grows slowly as the model learns, and weight decay keeps it from growing without limit. The gradient norm there is that tensor's gradient from the step the evaluation follows, *after* clipping. A gradient that falls to nothing in one layer means that layer has stopped learning; one that grows step after step means training is becoming unsteady.",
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
};
