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
  | "hub_datasets"
  | "tokens_char"
  | "tokens_bpe"
  | "tokens_bpe_encode"
  | "training_loop"
  | "loss"
  | "learning_rate"
  | "gradients"
  | "checkpoints"
  | "embeddings"
  | "position"
  | "attention"
  | "residual_stream"
  | "logit_lens"
  | "next_token_odds"
  | "temperature"
  | "top_k"
  | "generation_loop"
  | "sampling"
  | "kv_cache"
  | "compare"
  | "chat_is_continuation"
  | "hardware"
  | "break_it"
  | "snapshots"
  | "experiments"
  | "compare_runs"
  | "walkthrough"
  | "walk_embeddings"
  | "walk_attention"
  | "walk_mlp"
  | "walk_unembed";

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
  hub_datasets: {
    title: "Datasets from the Hugging Face Hub",
    body: [
      "The Hugging Face Hub is a public library of datasets (and models) that people and companies share. Each dataset has a *dataset card*: a page saying what the data is, where it came from, how it was gathered and under what licence it may be used. The lab shows the start of the card and its licence before anything is fetched.",
      "A dataset can come in several *configurations*: versions of it, such as one language of a multilingual corpus. Each configuration has *splits*, usually `train` and `validation` (sometimes `test`): parts its authors set aside for training and for checking. The lab takes the rows of one split, in order, and reads the column, or columns, you choose: plain text; a list of texts, one per line; or a conversation, each turn on its own line as `role: content`. Numbers, labels, images and audio are not text, so they cannot be chosen. It stops at the size you set, with whole rows only, and records how many rows it took of how many.",
      "The rows come from the Parquet files the Hub's dataset viewer has already converted every public dataset into. Some datasets are made by a *loading script*, a program that has to run to produce the data; the lab never runs a dataset's code, so one the Hub has not converted cannot be used. A *gated* dataset asks each person to accept its terms and sign in, which needs your own access token; the lab does not use tokens yet, so it only links to such a dataset's page.",
      "Why the licence matters: training text is copied into the model's weights in a blurred way, and a model can repeat passages it saw often. Some licences allow any use, some only research or non-commercial use, some ask that what you make from the data is shared under the same terms, and some datasets state no licence at all, which does not mean anything is allowed. The lab stores the licence, the dataset's id and the revision (the exact version) with every dataset it makes, so you can always say where the text came from.",
      "Companies care about this for the same reasons, at scale: what a model was trained on decides what it can do, what it may get wrong, and whether it can be used and sold at all. Knowing exactly which text went in (its source, version and licence) is how they answer questions about copyright, private data and bias, and how they make a model again from the same text.",
    ].join("\n\n"),
  },
  tokens_char: {
    title: "One token per character",
    body: [
      "A model does not read letters; it reads numbers. A *tokeniser* cuts text into pieces called tokens and gives each distinct piece a number, its *id*. The character tokeniser is the simplest that works: every distinct character is a token.",
      "Training it just collects the characters in the dataset's training text and sorts them by Unicode code point, so digits sit together, then capitals, then lower-case letters. The first character gets id 1, the next id 2, and so on. Id 0 is kept for the *unknown token*, shown as `�`: any character never seen in training, such as an emoji typed into a prompt, or a character that only appears in the validation text.",
      "The model can also write `�` itself. Its output is a score for every id, 0 included, and nothing stops id 0 being drawn: training never shows it as the next token, so its probability is pushed down, but in an early checkpoint, or at a high temperature, it can still come up. The lab leaves it in rather than hiding it, because that is what the model really does.",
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
  embeddings: {
    title: "Token embeddings: a row of numbers for each token",
    body: [
      "The model cannot do arithmetic with an id, so its first step looks each id up in a table, the *token embedding* `tok_emb`, of shape `(V, C)`: one row of `C` numbers for each of the `V` tokens in the vocabulary. Token id 17 simply becomes row 17. The top strip is the chosen token's row, one cell per number: red above zero, blue below, grey near zero, and a stronger colour for a larger number (the scale under the strips gives the values).",
      "The rows start as small random numbers (spread 0.02) and training moves them. Nothing says what any one number means. Tokens that turn up in similar places get pushed towards similar rows, because that helps predict what comes next.",
      "The same table is used again at the very end. The output projection shares its weights (*weight tying*), so a token's score as the next token is the dot product of the final vector with that token's row. **Nearest neighbours** compares rows by *cosine similarity*, the cosine of the angle between them: 1 for the same direction, 0 for unrelated, -1 for opposite. Close neighbours tend to be tokens that could stand in for each other.",
      "**The vocabulary map** squashes every row to two numbers by principal component analysis (PCA): the table is centred on its average row, and each token is placed by how far its row lies along the two directions in which the rows spread out most. Only two of the `C` directions survive, so closeness on the map is a hint; the neighbours list, which uses all `C` numbers, is the measure.",
      "Try opening an early checkpoint and the last one. Early on the map is a shapeless cloud; after training, digits, capitals, punctuation or spaces start to gather.",
    ].join("\n\n"),
    excerpt: "embeddings",
  },
  position: {
    title: "Position embeddings, and the sum that enters the first block",
    body: [
      "Attention on its own cannot see order: *dog bites man* and *man bites dog* hold the same tokens. So a second table, the *position embedding* `pos_emb` of shape `(block_size, C)`, has one learned row for each position from 0 to `block_size - 1`. The token at position 4 gets row 4, whatever the token is.",
      "The two are added number by number: `x = tok_emb[id] + pos_emb[position]`, shape `(T, C)` for the whole prompt. The three strips are lined up so that each column is one of the `C` numbers, and the bottom strip is the top two added together. Dropout is applied to the sum while training; when exploring it is off.",
      "This sum is the start of the *residual stream*, the vector each block reads and adds to. Because the position rows are learned, the model works out for itself how to mark where a token is; there is no formula. There is no row for a position past `block_size - 1`, which is why the model reads at most `block_size` tokens and a longer prompt is cut to its last ones.",
      "Try choosing the same token at two positions in the prompt: the token's strip stays the same, and only the position's part of the sum changes.",
    ].join("\n\n"),
    excerpt: "embeddings",
  },
  attention: {
    title: "Attention: each token gathers from the tokens before it",
    body: [
      "In every block, each token makes three vectors from its layer-normed residual stream, all with one linear layer: a *query* (what am I looking for?), a *key* (what do I contain?) and a *value* (what do I pass on?). Each is split into `H` heads of `D = C / H` numbers, so every head works on its own, smaller vectors: shape `(H, T, D)`.",
      "For one head, the score of token `i` for token `j` is the dot product of `i`'s query with `j`'s key, divided by `√D` so wide heads do not give huge scores: `scores = q @ kᵀ / √D`, shape `(T, T)`. The *causal mask* sets every score with `j > i` to minus infinity, since a token may not look ahead (or predicting the next token would be as easy as reading it). Softmax then turns each row into weights between 0 and 1 that sum to 1. That `(T, T)` matrix is the *attention pattern*: it is what these views show.",
      "Each token's output is the weighted average of the values it attends to, `pattern @ v`. The heads' outputs are put side by side again, mixed by one more linear layer (`proj`) and added to the residual stream.",
      "The grid has a strip for every head in every layer: how much of the chosen token's attention goes to each token up to it, in a stronger colour for more (see the scale beside the grid). Most weights are small, so the scale is stretched to show them: its first steps are narrow. Each strip sums to 1. A switch scales each head to its own largest weight, to compare the shapes of heads whose weights are all small. Hover over or focus a head to see its pattern laid over the prompt; open it to see the whole `(T, T)` pattern, where row `i` is token `i` looking, column `j` the token looked at, and everything above the diagonal is none: a later token cannot be looked at, which the map draws as a hole rather than as a small weight.",
      "Try looking for heads that put nearly all their weight on the previous token, or on the first token (a common place for a head to rest when nothing else helps), and compare them between an early and a late checkpoint.",
    ].join("\n\n"),
    excerpt: "attention",
  },
  residual_stream: {
    title: "The residual stream, block by block",
    body: [
      "The residual stream is each token's running vector, shape `(T, C)`, flowing from the embeddings to the end. A block never replaces it: it reads a normalised copy, and adds what it works out back in, `x = x + attn(ln_1(x))`, then `x = x + mlp(ln_2(x))`. Whatever the embeddings put in can travel straight to the end, and each block only has to learn a correction.",
      "The bars are the stream's size after the embeddings and after each block: its *norm*, the square root of the sum of its `C` numbers squared, for the chosen token, with the average over the prompt's tokens beside it. Since every block adds to the stream, it usually grows with depth. Each layer norm (`ln_1`, `ln_2`, and `ln_f` at the end) rescales a vector to mean 0 and spread 1, then applies a learned scale and shift, so every layer sees inputs of a steady size however large the stream grows.",
      "Try the first token of the prompt, which can attend only to itself, against a token near the end.",
    ].join("\n\n"),
    excerpt: "block",
  },
  logit_lens: {
    title: "The logit lens: the model's guess after each block",
    body: [
      "At the very end, the model turns the residual stream into one score per vocabulary token: the final layer norm, then the output projection, `logits = head(ln_f(x))`, from `(T, C)` to `(T, V)`. Softmax makes the scores probabilities. The *logit lens* applies those same two steps to the stream part-way through, after the embeddings and after each block, to ask: if the model had to answer now, what would it say?",
      "Each row of the table is one stage, with its five likeliest next tokens after the chosen one. The last row is the model's real answer: after the last block, the lens *is* the model's output. The last two columns trace that final answer back through the stages: its rank among all `V` tokens and its probability under each stage's lens, which the chart above also plots. Where it reaches the top and stays there is roughly where the answer forms. Straight after the embeddings the lens often guesses the chosen token itself: with tied weights, a token's own vector tends to score highest against its own row.",
      "This is an approximation people use to peek at intermediate layers, not something the model was built to do: only the last layer is trained to be read this way. Earlier streams are work in progress in a form the final norm and projection were never fitted to, so their guesses can look worse, or stranger, than what those layers have actually worked out.",
      "Try a prompt whose next token is obvious, such as the middle of a common word, which often settles early, and one that is not, which settles only in the last block if at all.",
    ].join("\n\n"),
    excerpt: "unembed",
  },
  next_token_odds: {
    title: "Next-token odds",
    body: [
      "The model's whole output is one score (a *logit*) for every vocabulary token, at every position: its guess at the token that comes next. This panel shows the guesses after the chosen token. Softmax turns the scores into probabilities, `p_i = exp(z_i) / Σ_j exp(z_j)`: each between 0 and 1, all summing to 1. Only the gaps between scores matter; adding the same number to every score changes nothing.",
      "The list shows the 20 likeliest tokens. The thin bar and the right-hand number are the model's own probabilities; the thick bar is after temperature and top-k, which is what generation draws from. To write text, one token is picked at random in proportion to its probability (the code below), so a token at 30% is picked about three times in ten: the favourite is not always the one chosen.",
      "Training pushes these numbers around: the loss at a position is minus the log of the probability given to the token that really came next.",
      "Try choosing an earlier token in the strip, to see what the model expected there, and compare it with the token that actually follows.",
    ].join("\n\n"),
    excerpt: "sample",
  },
  temperature: {
    title: "Temperature",
    body: [
      "Temperature divides every score before softmax: `softmax(z / T)`. Softmax cares about the gaps between scores, so a temperature below 1 widens them and the favourite takes more of the probability (more cautious, predictable and repetitive text); above 1 narrows them and the probability spreads out (more surprising text, and more mistakes). At 1 the model's own probabilities are left as they are.",
      "Dividing by 0 is undefined; the limit as the temperature falls to 0 is *greedy* decoding, every bit of probability on the single highest score. The lab treats any temperature below 0.0001 as exactly 0: so small a temperature already puts all but a vanishing share of the probability on the top score (unless two scores are all but tied), so the result is indistinguishable from greedy, and an exact 0 cannot be divided by. Far above 1 every token heads towards the same probability, `1 / V` (or `1 / k` with top-k on, since only `k` tokens are left); the box takes temperatures up to 100.",
      "Try sliding from 1 down to 0.5 and watch the top token's share grow, then up to 2 and watch the tail fill in.",
    ].join("\n\n"),
    excerpt: "temperature",
  },
  top_k: {
    title: "Top-k",
    body: [
      "A model gives every token some probability, however unlikely, and the long tail adds up: sampling from it now and then picks something absurd, and one bad token can derail everything after it. Top-k keeps only the `k` highest-scoring tokens. Every other score becomes minus infinity, which softmax turns into exactly 0, so the kept tokens share out all the probability; at temperature 1 they keep the same proportions to each other.",
      "Top-k is applied before temperature, but neither changes the order of the scores, so the same `k` tokens are kept either way. A `k` of 0, or at least the vocabulary size, keeps every token.",
      "Try `k` = 1, which is the same as greedy, then 5, and see how much probability the tail held.",
    ].join("\n\n"),
    excerpt: "top_k",
  },
  generation_loop: {
    title: "The generation loop",
    body: [
      "The model only ever answers one question: given these tokens, how likely is each possible next token? Writing text is a loop around that question, and each turn of it is one *step*:",
      "1. Run the tokens so far through the model, `idx` of shape `(1, T)` to logits of shape `(1, T, V)`, and keep only the last row, `(V,)`: the scores for the token after the last one.",
      "2. Reshape those scores into probabilities with temperature and top-k.",
      "3. Pick one token at random, in proportion to its probability.",
      "4. Append it, so the next step reads it as part of its input, and go back to 1.",
      "The diagram shows the step chosen above with its real numbers: how many tokens went in, the likeliest candidates, and the one picked. The model reads at most `block_size` tokens, so once the text is longer it reads only the last `block_size` and forgets the start.",
      "Here, **Next token** is one request for one step on the text so far, and **Run 20** is one request for 20 steps, streamed as they are made. Every request starts its random numbers afresh from its seed, so step `i` is asked for with seed + `i`: each step gets its own random draw, and the same steps on the same seed write the same text again. Run 20 from step `n` starts from seed + `n` and draws on from there, so it can write different text from twenty presses of Next token, but it too writes the same text every time.",
      "Clicking another candidate *branches*: that step is asked for again with the token *forced*, and what came after it is dropped. The server still makes the random draw for a forced step, then takes the forced token instead, so within one request the later draws are the same as they would have been. Each request sends the token ids so far, not the text. Text would be cut into tokens afresh, and a model does not always write the tokens its tokeniser would choose: with byte-pair encoding it can write half a character, or two tokens that encoding the text would merge into one. Sent as ids, every step reads exactly the tokens in the strip, and so do the panels above when you choose one.",
      "Try a few presses of Next token, then click a less likely candidate and watch the text go another way; Undo puts the old text back.",
    ].join("\n\n"),
    excerpt: "generate_loop",
  },
  sampling: {
    title: "Picking a token at random",
    body: [
      "The bars are the step's 20 likeliest candidates, with the probabilities the pick was made from: after temperature and top-k, not the model's own. The highlighted one is the token taken.",
      "To pick, lay the tokens end to end along a line from 0 to 1, each taking up as much of the line as its probability. The running sums `ends = probs.cumsum()`, shape `(V,)`, are where each token's stretch ends. A random point on the line, `rand() × ends[-1]`, lands on one of them: the first token whose stretch ends beyond the point (`searchsorted`). A token at 30% is picked about three times in ten, so the favourite is not always the one chosen, and a token with probability 0 (cut off by top-k) takes up no room and can never be picked.",
      "The random numbers come from their own generator, started from the seed on the CPU, so a seed means the same thing on any machine. At temperature 0 all the probability is on the top score, so every draw lands on it and the seed makes no difference.",
      "Try the same seed twice (Start again, then the same steps): the same text comes back. Then change the seed, or raise the temperature, and see how soon the text goes its own way.",
    ].join("\n\n"),
    excerpt: "sample",
  },
  kv_cache: {
    title: "The key-value cache",
    body: [
      "In every block, attention makes a query, a key and a value for each token. A new token's query is compared with the keys of every token up to it, and it gathers their values. Without a cache, every step runs the whole window through the model again and makes every key and value again, though all but the newest are exactly what the last step made.",
      "**What is stored:** for each layer, the keys and the values of every token so far, two tensors of shape `(1, H, T, D)`. With the cache, a step runs only the new token: its query, shape `(1, H, 1, D)`, is scored against the cached keys with its own appended, `(1, H, T, D)`, and its own key and value are added to the cache (`torch.cat` along the positions).",
      "**Why the earlier ones never need making again:** attention is causal. A token's key and value come from its own vector in that layer, which depends only on it and the tokens before it, since no position can see a later one. Adding a token at the end changes nothing at the positions before it.",
      "**What it costs:** memory. The cache holds `2 × n_layer × T × n_embd` numbers, growing by `2 × n_layer × n_embd` with every token; at 4 bytes a number, a 6-layer model 384 wide needs about 18 KB per token. It grows with every token and with every layer, so long texts in deep, wide models need a great deal of it, though the weights themselves usually still take more.",
      "**What it changes:** speed, not the text. Both ways compute the same numbers, but add them up in a different order, so they can differ in the last decimal places; only a near tie between two tokens could ever tip the other way. The race below runs the same prompt, seed and length both ways and says whether the two texts came out identical.",
      "The row of cells shows the step chosen above: each cell a position the model read, *computed* this step or *reused* from the cache. The first step of a request has an empty cache and computes the whole text; after that it is one position a step. Each Next token is a request of its own, and the cache lasts only for one request, so a single step always computes everything: Run 20 and the race show the reuse.",
      "**Past the context:** once the text is longer than `block_size`, the model reads only the last `block_size` tokens, and the window slides along by one each step. Every token in it is now one position earlier than before, so its position embedding has changed, and with it every key and value made from it: everything cached would be wrong. So the cache is dropped and every step recomputes the whole window, and the cell row shows no reuse.",
      "Try the race with a length that runs past the context, and watch the cache's line climb to meet the other once the window starts to slide.",
    ].join("\n\n"),
    excerpt: "kv_cache",
  },
  compare: {
    title: "Two checkpoints on one prompt",
    body: [
      "The same prompt runs through two checkpoints, and each side shows what that model made of it: its tokens, the chosen token's attention in every head, the logit lens with the final answer traced through the stages, and the likeliest next tokens. Every number on each side comes from that checkpoint alone.",
      "Two checkpoints of one run share their tokeniser and their shape, so the views line up token for token, and choosing a token on one side chooses it on both. Between an early and a late checkpoint, look for attention patterns that sharpen (a head that settles on the previous token), an answer that forms in an earlier block, and odds that go from nearly even to confident.",
      "Two runs with different tokenisers cut the same text into different tokens, so token 3 on one side is not token 3 on the other: the two sides no longer line up, and each keeps its own chosen token. Two runs with the same tokeniser but different context lengths read different stretches of a long prompt (each its last `block_size` tokens), so the sides are lined up from the end, by the tokens each actually read. Two runs of different shapes have different numbers of layers and heads, so their grids differ in size too.",
      "Try the run's first checkpoint against its last: the first often guesses almost evenly, or repeats the commonest tokens of the training text.",
    ].join("\n\n"),
  },
  chat_is_continuation: {
    title: "A model continuing a script",
    body: [
      "This is not an assistant. The model has only ever read the text of the dataset it was trained on, and it was never trained on conversations. Nothing in it knows what a question is, or that it is being spoken to.",
      "To chat, the app writes the conversation out as a script, one line per message, and ends it where the model's next line begins:",
      "`You: Hi\\nModel: Hello\\nYou: How are you?\\nModel:`",
      "A new line inside a message becomes a space, so every message stays on its own line. **Show the exact text sent to the model** shows the script for the reply chosen, character for character. \"You:\" and \"Model:\" are just text, cut into tokens like the rest; if the training text has few lines like these, the model has little idea what follows \"Model:\" beyond what usually follows a colon.",
      "Then the model does the only thing it can: it continues the text, one token at a time. Each step runs the script and the reply so far through the model, `(1, T)` token ids to `(1, T, V)` scores (with the key-value cache, only the newest token is computed afresh until the script is longer than the context; after that every step reads the whole last-`block_size` window again, and in a chat, which sends the whole conversation each time, that soon happens), keeps the last row `(V,)`, turns it into probabilities with temperature and top-k, and draws one token. The reply ends at the first token that holds a new line, since the script's next line would be yours, or after the maximum number of new tokens. That last token is shown in the reply, so you can see the new line that ended it; the reply's text is what came before it, without the space after \"Model:\".",
      "**What it cannot do.** It cannot remember: each reply is a new request that sends the whole conversation again (your messages as text, cut into tokens afresh; its own earlier replies as the very token ids it wrote, so it reads them as it wrote them), and once that is longer than the model's context (`block_size` tokens) it reads only the last `block_size` of them, so the start of a long conversation is simply gone. It cannot look anything up: nothing leaves your machine, and the model has no store of facts beyond patterns in its weights. It cannot understand a question: a reply that looks like an answer is the shape of text it has seen, not a thought about yours.",
      "**What it can show you.** The assistants you may have used work the same way underneath: tokens in, a probability for every possible next token out, one picked, repeat. Theirs are vastly larger models, trained on far more text and then trained further on conversations. Here the whole loop is small enough to inspect: choose any token of a reply to see what else the model might have written there, and open it in Explore to follow it through every layer. Real question answering comes from that further training, and a later part of this project, fine-tuning an open model, is where it will come in.",
      "Each reply is drawn with seed + the number of replies before it, so the same conversation with the same settings gives the same replies, but each reply gets its own random draws. Try asking the same thing at temperature 0 (always the likeliest token) and at 1.5, and look at the candidates of the first token in each.",
    ].join("\n\n"),
    excerpt: "generate_loop",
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
  walkthrough: {
    title: "The walkthrough: one token through the whole model",
    body: [
      "The model reads every token of the prompt at once, but each token has a path of its own through it: its *residual stream*, a vector of `C` numbers (the model's width). The walkthrough follows the chosen token's stream through every operation of `GPT.forward`, in the order the code does them, with the numbers this prompt really produced at each one and the line of code that does it, marked beside.",
      "Each step gives its formula in the code's own names, a sentence on what just happened, and what went in and came out, with their shapes. A vector is a strip of cells, one hue above 0 and another below, in a stronger colour the further a number is from zero. Each strip is scaled to its own largest size (the legend under it gives the values), so the colours of two strips cannot be compared; attention weights and probabilities, shares of 1, are on a fixed 0-to-100% scale instead. Hover over a cell, or focus the strip and use the arrow keys, to read its exact number, and copy the whole vector as a list. A matrix, such as every token's keys, is a grid with the row in use marked. Numbers are rounded to 4 places; a matrix is cut to the 64 rows around the row in use and its first 64 columns, and the `V` scores and probabilities to the 50 highest, but the shape given is always the whole value's.",
      "The attention steps are for one head at a time: choose it with the head picker. Above the steps, the flow view draws the whole pass at once: the attention of every head from the chosen token, and how long the stream is and how much attention and each MLP add to it. Choosing a part of it opens its step. A model trained with a *Break it* switch on is followed as it was built: a part it was built without has no step, and the panel names what was left out.",
      "Try the first token of the prompt, which (with the causal mask) can attend only to itself, and then the last; or the same token at an early checkpoint and a late one, to see the scores sharpen.",
    ].join("\n\n"),
  },
  walk_embeddings: {
    title: "Embeddings: from a token id to a vector",
    body: [
      "The token's id picks one row of the token table `tok_emb`, shape `(V, C)`: `C` learned numbers that stand for that token wherever it appears. Its position picks a row of the position table `pos_emb`, shape `(block_size, C)`, the same for every token at that position. Their sum, `x = tok + pos`, starts the residual stream: `(B, T, C)` in the code, for a batch of `B` prompts of `T` tokens (here one prompt, so `B = 1`), and `(C,)` for the token followed here.",
      "Attention weighs tokens by what they are, not where they are, so the position vector is the model's direct way of knowing where a token stands. A model built without position embeddings starts the stream from the token vector alone, and is left only indirect hints of order: with the causal mask, a token's place changes which tokens it can see.",
      "With weight tying (on unless its switch was turned off) the same token table is used again at the very end, to score every possible next token.",
      "Try a token at the first checkpoint and at the last: every table starts as small random numbers (a spread of 0.02), so early vectors are short and say little.",
    ].join("\n\n"),
  },
  walk_attention: {
    title: "Attention: gathering from the tokens before",
    body: [
      "Each block starts with attention. Layer norm `ln_1` rescales the stream to mean 0 and spread 1 and applies a learned scale and shift; attention reads this normalised copy (pre-norm) and the stream itself is left as it was. One linear layer, `qkv`, makes a query, a key and a value from it, `C` numbers each, split into `H` heads of `D = C / H`.",
      "For the chosen head, the token's query is compared with every token's key: `scores = q @ kᵀ / √D`, one score per token, shape `(T,)` for this token. The causal mask sets the scores against later tokens to minus infinity, so they get no weight; softmax turns the rest into weights between 0 and 1 that sum to 1.",
      "The head's output is the weighted sum of the tokens' values, `D` numbers. The `H` heads' outputs side by side make `C` numbers again, mixed by `proj` into the attention output, which is added to the stream: `x = x + attn_out`. In a model built without residual connections it replaces the stream instead.",
      "Try a head whose weight piles onto one token, and follow that token's value into the head's output; then compare, in the add step, the length of what attention adds with the length of the stream.",
    ].join("\n\n"),
  },
  walk_mlp: {
    title: "The MLP: each token on its own",
    body: [
      "After attention, the MLP works on each token without looking at the others. Layer norm `ln_2` normalises the stream again; `fc` widens its `C` numbers to `4C`; GELU keeps positive numbers almost as they are and squashes negative ones to 0 or just below; `proj` brings the `4C` back to `C`. The result is added to the stream: `x = x + mlp_out`.",
      "Without a bend like GELU in the middle, two linear layers would be no more powerful than one. Each of the `4C` widened entries is a neuron; the GELU step counts how many are active (above 0) for this token.",
      "A model built without MLPs has none of these steps: each of its blocks is attention alone.",
      "Try a common token and a rare one, and compare how many neurons each leaves active and how much each MLP adds to the stream.",
    ].join("\n\n"),
  },
  walk_unembed: {
    title: "Unembedding: from the stream to next-token odds",
    body: [
      "After the last block, the final layer norm `ln_f` normalises the stream once more, and the output projection `head` turns its `C` numbers into one score (a *logit*) for each of the `V` tokens: `logits = head(x)`. With weight tying the projection's matrix is the token table itself, so each score is the dot product of the stream with that token's own embedding.",
      "Softmax makes the scores probabilities that sum to 1, `probs = softmax(logits / temperature)`, here at temperature 1: the model's own odds, before any temperature or top-k a generation adds. The step shows the 50 highest; the shape `(V,)` is the whole.",
      "Try a prompt that stops part-way through a common word, where the next token should be clear, and see how much of the probability the top token takes.",
    ].join("\n\n"),
  },
};
