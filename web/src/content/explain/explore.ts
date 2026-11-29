/**
 * The teaching text of Explore: the model opened up, layer by layer, and generation.
 * Loaded when a panel first asks for one of its topics (see `../explain.ts`).
 */

import type { ExplainEntry, ExploreTopic } from "../explain";

export const entries: Record<ExploreTopic, ExplainEntry> = {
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
  attribution: {
    title: "Attribution: what each part pushed into one score",
    body: [
      "The residual stream at the chosen token is a running sum. The embeddings put in the first vector: the token's vector, plus its position's in a model with position embeddings (a model built without them starts from the token's vector alone); then, in each block, every attention head adds its output (its `D` mixed values through its own slice of the output projection `proj`), `proj` adds its bias, the same for every token (the *attention bias*), and the MLP adds its output. Add all of these up and you have the final stream `x`, `C` numbers, exactly. That is `(N, C)`: `N` parts, one for the embeddings and, for each of the `L` layers, `H` heads, the attention bias and the MLP (a model without MLPs has none to show).",
      "The last step turns `x` into scores: the final layer norm, then the unembedding. The norm takes away the mean, `x − mean(x)`, divides by `std(x)`, multiplies by `weight` and adds `bias`; the unembedding then gives one score per token, `@ unembeddingᵀ`. Everything in it is linear in `x` except `std(x)`, the norm's scale. The server holds that scale at the value it actually had for the whole stream at this token, and puts each part `p` through on its own: `p − mean(p)`, divided by that same `std`, times `weight`, then `@ unembeddingᵀ`, `(N, C)` to `(N, V)`. The norm's bias goes through once, on its own. Each bar is one part's score for the chosen candidate: its *direct contribution*, how far it pushed that token's score up (to the right) or down (to the left). The parts and the bias add up to the real score, to within rounding, and the panel shows both. In a model built without the final layer norm nothing is held: the stream goes straight to the unembedding.",
      "**What the bars are not.** They are not \"what caused the answer\". The split is exact only with the scale held where it was: the scale comes from all the parts together, so taking one away would change every other part's share as well. And a bar is a *direct* effect only: a head can matter mostly by changing what a later head or MLP reads, and that shows up in the later part's bar, not in its own. A part with a small bar can still matter a great deal through the parts after it. Switching it off shows its total effect.",
      "A score only matters relative to the others: softmax gives the same probabilities when every token's score goes up by the same amount. **Push less the average token's** shows each part's push on this token less its average push over all `V` tokens: a part that raises every token alike has a long bar on the score and a short one here, and changes no probability. These do not add up to the score.",
      "Try choosing a candidate other than the top one and see which parts change sign; then click the longest bar to switch that part off, and see whether the odds move as far as the bar suggests.",
    ].join("\n\n"),
    excerpt: "unembed",
  },
  ablation: {
    title: "Switching parts off: what changes without them",
    body: [
      "To find out what a part does, take it away and run the same prompt again. Switching off an attention head replaces its slice of the mixed values, `(T, D)` for this prompt, before the heads are joined and passed through `proj`; switching off an MLP replaces what it adds to the residual stream, `(T, C)`. A whole block is all its heads, its attention bias and its MLP: zeroing the heads alone would leave `proj`'s bias, which it adds whatever the heads say. The server writes back what it really switched off, with a block counted out into its parts, and the banner shows it.",
      "**Zeros** puts nothing in the part's place, as if it were not there. But the model never saw zeros there while training, so part of what changes is the model being fed something it has never met, not only the missing part. **Its average over the prompt** puts in the part's average output over every token of this prompt, the same vector at every token: it keeps the part's usual background and removes only what it says about each token in particular, which is gentler. The average is over the whole prompt, including tokens after the chosen one, so an early token is given a little of what comes later. A block's attention bias is the same at every token, so its average is itself: a block switched off this way keeps it.",
      "The odds then set the damaged model's own probabilities beside the whole model's. The change is the part's *total effect*: everything after it reads a different stream, so later heads and MLPs react to what is missing, and the final norm rescales what is left. That is why the change can be far larger, or far smaller, than the part's bar in the attribution chart. A small change does not prove a part useless either: on this prompt and token it may have had little to do.",
      "Step through writes from the damaged model too, without the key-value cache (the server recomputes the whole text at every step), so with the average each step takes it afresh over the text the model reads.",
      "Try switching off one head at a time in the first layer and then the last; then a whole block, by zeros and by its average, and compare how far the top token falls.",
    ].join("\n\n"),
    excerpt: "block",
  },
  surprise: {
    title: "Surprise: the loss, token by token",
    body: [
      "Training makes the model better at one thing: giving a high probability to the token that really comes next. The *surprise* at a token is `−ln p`, `p` being the probability the model gave that token before it saw it. A token it was sure of (`p = 1`) costs 0; one it gave 1 chance in 100 costs `ln 100 ≈ 4.6`. The mean over a text is the same quantity training lowers, the *loss* (cross-entropy), measured on your text instead of a training batch, so it will not match the run's reported loss exactly.",
      "The unit is the *nat*, because the logarithm is the natural one (base e). One nat is `1 / ln 2 ≈ 1.443` *bits*, so multiply by 1.443 to get bits: how many yes-or-no answers that much surprise is worth. The *perplexity* is `e` to the mean loss: a perplexity of 5 means the model was on average as unsure as if it were choosing evenly among 5 tokens. Spreading the probability evenly over all `V` tokens of the vocabulary costs `ln V` at every token, the *uniform level*: a model above it is doing worse than knowing nothing.",
      "The arithmetic, for a text of `T` tokens: the model gives logits `(T, V)`; `log_softmax` turns each row into log-probabilities; each row's entry for the token that actually came next, negated, is that token's surprise, `(T − 1,)`. The first token has none: nothing came before it to predict it from. A text longer than the context `B` is read in windows of `B` tokens that overlap by half (they start every `B // 2` tokens), and each token is scored from the earliest window that holds it: the first `B` tokens are read as the start of a text, and every later token sees at least `B // 2` tokens before it. The whole text is scored, nothing is cut, up to 20,000 tokens at once (10,000 when comparing two checkpoints, since the text is then read twice).",
      "**Training text usually scores lower.** Training lowered the loss on text like the training set, so a passage from it is usually less surprising than new text of the same kind. A gap between two texts is not a measure of memorising on its own, though: part of it can be memorising, and part can be that the texts differ in style, topic or length. The fair comparison is text held back from the same files, the validation split, which this panel cannot fetch yet (a short run may also never have read the very passage you paste: it trains on windows drawn at random). The same goes for private writing: a model can learn a passage well enough to repeat it, so if one trained on private notes finds a passage of them unusually unsurprising, compared with similar writing it never saw, treat that as a warning sign before sharing it, not as proof either way.",
      "Comparing with another checkpoint of the same run shades each token by the later checkpoint's surprise less the earlier's: below 0, training made that token less surprising. With another run, it is that run's surprise less this one's. If the two models have different context lengths they read the text in different windows, so part of a difference can be one of context, not of what was learnt.",
      "Try the training text's opening against a passage of your own in the same style and of similar length; then compare an early checkpoint with the latest and see which tokens training made easy first.",
    ].join("\n\n"),
    excerpt: "loss",
  },
  neurons: {
    title: "Neurons: what makes one fire",
    body: [
      "Each block's MLP widens every token's `C` numbers to `4C` with `fc`, bends each of them through GELU and narrows them back with `proj`. Each of the `4C` numbers after GELU is one *neuron*'s activation at that token, `(T, 4C)` per layer for a prompt. GELU is above 0 exactly where its input is, and never below about −0.17, so here a neuron *fires* when its activation is above 0. Neuron `n` then adds its activation times column `n` of `proj`'s weight, `(C,)`, to the residual stream.",
      "To see what a neuron responds to, the lab builds an *index* of one checkpoint. First the run's training text is cut into its tokens (unless that was done before: the tokens are kept for next time); then a fixed sample of it is read, up to 2,000 windows of the model's context and at most 256 tokens each, drawn with a fixed seed (fewer for a short text or a large model; the status says how many). For every neuron of every layer it keeps the 12 windows where it fired highest, one example per window, and its *firing rate*: the fraction of every position read where it was above 0. It runs in the background, one index at a time across the lab, and is kept beside the checkpoint.",
      "A passage is shaded by the neuron's activation at each token: stronger colour for more, from 0 up to its highest activation in the passages shown; tokens at or below 0 take the faintest step. Along each passage the activations are stored at half precision, which keeps about three significant figures, so they are slightly rounded; the peak's own value is exact. *Raises* and *lowers* come from the weights alone: the neuron's output column through the final norm's weight and the unembedding, the change in each token's score per unit of activation. That is its direct effect only: what later layers make of what it writes is left out.",
      "**What the passages do not show.** They show what excites the neuron most, not everything it does: it has smaller activations elsewhere too, and a slightly negative one wherever it does not fire. Most neurons respond to several unrelated things (they are *polysemantic*), all the more in a model this small, which has few neurons for everything it learns, and many have no tidy meaning at all. And the sample is at most about half a million tokens of the training text, so a rare trigger may never come up in it. Read the passages yourself; a few that share a word do not make a neuron a detector of that word.",
      "A neuron that never fired in the sample has no passages: its input stayed below 0 at every position read. It may be *dead* (training pushed it below 0 everywhere), or what makes it fire is not in the sample.",
      "Try choosing a token in the prompt and opening the neuron most active there: do its passages share anything with your token? Then open the walkthrough's GELU step for the same block, which counts how many neurons fire at that token.",
    ].join("\n\n"),
    excerpt: "mlp",
  },
  reproduce: {
    title: "Reproducing a number in Python",
    body: [
      "Every number on this panel comes out of the model's own code, and the program here computes it again in a few lines you can run yourself: with this checkpoint, this prompt and these settings filled in, it prints what the panel shows. It is for checking that nothing is hidden, and above all for changing: once it runs, the model is yours to poke at.",
      "In a terminal, go to the repository's `server` folder and start Python with the lab's packages: `cd server && uv run python` (or a notebook started there). Paste the program. It opens the same data folder the lab is using (its `MODELLAB_DATA`; the path is written in the code), loads the checkpoint on the CPU with `modellab.lab`, and from then on uses only PyTorch and the model's own parts: `gpt.blocks[0].attn` is the very `CausalSelfAttention` of `model/gpt.py`, and `loaded.forward` runs `GPT.forward` with nothing switched off unless you ask.",
      "The printed numbers are rounded to 4 places, as the server rounds them, so they should agree with the panel to the last digit shown, or within a unit or two of it: the same sums done in a different order differ in the last bits. Step through writes without the key-value cache here, which can tip a near tie the other way, very rarely.",
      "**What to try.** Change `p` to another token, or `layer` and `head`, and see the panel's other answers; change the prompt; switch a head off with `loaded.switch_off([{'kind': 'head', 'layer': 0, 'head': 1}])` and pass the result as `edits=`; load another step (`lab.load(run_id, step=...)`) to see what training changed; or `copy.deepcopy(loaded.model)` and change a weight, never the loaded model itself, which the lab shares.",
    ].join("\n\n"),
  },
};
