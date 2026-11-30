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
      "With *weight tying*, the output projection uses the token table again to score the final vector against each row. With tying off, it uses a separately learned table. **Nearest neighbours** compares rows by *cosine similarity*, the cosine of the angle between them: 1 for the same direction, 0 for unrelated, -1 for opposite. Close neighbours tend to be tokens that could stand in for each other.",
      "**The vocabulary map** squashes every row to two numbers by principal component analysis (PCA): the table is centred on its average row, and each token is placed by how far its row lies along the two directions in which the rows spread out most. Only two of the `C` directions survive, so closeness on the map is a hint; the neighbours list, which uses all `C` numbers, is the measure.",
      "Try opening an early checkpoint and the last one. Early on the map is a shapeless cloud; after training, digits, capitals, punctuation or spaces start to gather.",
    ].join("\n\n"),
    excerpt: "embeddings",
  },
  position: {
    title: "Position embeddings, and the sum that enters the first block",
    body: [
      "The causal mask can give clues to order through the tokens visible at each position. When explicit positions are enabled, a second table, the *position embedding* `pos_emb` of shape `(block_size, C)`, has one learned row for each position from 0 to `block_size - 1`. The token at position 4 gets row 4, whatever the token is.",
      "With position embeddings on, the two are added number by number: `x = tok_emb[id] + pos_emb[position]`, shape `(T, C)` for the whole prompt. The three strips are lined up so that each column is one of the `C` numbers, and the bottom strip is the top two added together. Dropout is applied to the sum while training; when exploring it is off.",
      "With positions off the *residual stream* starts from the token vector alone. Each block updates that stream. Because the position rows are learned, the model works out for itself how to mark where a token is; there is no formula. There is no row for a position past `block_size - 1`, which is why the model reads at most `block_size` tokens and a longer prompt is cut to its last ones.",
      "Try choosing the same token at two positions in the prompt: the token's strip stays the same, and only the position's part of the sum changes.",
    ].join("\n\n"),
    excerpt: "embeddings",
  },
  attention: {
    title: "Attention: how each token gathers from others",
    body: [
      "In each GPT block, one linear layer makes three vectors for each token from its residual stream, after layer norm if the model uses it. These are the *query* (what am I looking for?), *key* (what do I contain?) and *value* (what do I pass on?). Each is split into `H` heads of `D = C / H` numbers, so every head works on its own, smaller vectors of shape `(H, T, D)`.",
      "For one head, the score of token `i` for token `j` is the dot product of `i`'s query with `j`'s key, divided by `√D` so wide heads do not give huge scores. The score matrix `scores = q @ kᵀ / √D` has shape `(T, T)`. When used, the *causal mask* sets scores with `j > i` to minus infinity to keep each token from looking ahead at the answer. GPT built without the mask can attend to later tokens. Softmax turns each row's scores into weights between 0 and 1 that sum to 1. The resulting `(T, T)` matrix is the *attention pattern*.",
      "Each token's output is the weighted average of the values it attends to, `pattern @ v`. The heads' outputs are put side by side again, mixed by one more linear layer (`proj`) and added to the residual stream.",
      "The grid has a strip for every head in every layer. Stronger colours show where more of the chosen token's attention goes. The steps at the low end of the scale are narrow to make small weights visible. Each strip sums to 1. A switch scales each head to its own largest weight. Hover over or focus a head to see its pattern on the prompt. Open it to see the whole `(T, T)` pattern, with token `i` looking at token `j` in row `i`, column `j`. With a causal mask, the map marks cells above the diagonal as masked.",
      "Try looking for heads that put nearly all their weight on the previous token, or on the first token (a common place for a head to rest when nothing else helps), and compare them between an early and a late checkpoint.",
    ].join("\n\n"),
    excerpt: "attention",
  },
  residual_stream: {
    title: "The residual stream, block by block",
    body: [
      "The stream carries one vector per token from the embeddings to the end. Together they have shape `(T, C)`. With residual connections on, a block adds its attention output and then its MLP output if it has one. With layer norm and residual connections on, the first addition is `x = x + attn(ln_1(x))`. The existing vector can carry information forward alongside the added output. With residual connections off, the attention output replaces the stream, and the MLP output replaces it again if the block has an MLP.",
      "The bars show the stream's *norm* after the embeddings and each block, for the chosen token and averaged over the prompt. A norm is the square root of the sum of the vector's `C` numbers squared. Each enabled layer norm (`ln_1`, `ln_2`, and `ln_f` at the end) subtracts the mean and divides by `sqrt(variance + epsilon)`, then applies a learned scale and shift. Epsilon keeps the divisor positive even when all entries are equal.",
      "Try the first token against a token near the end. With the causal mask on, the first token can attend only to itself. With the mask off, it can also attend to later tokens.",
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
      "In every block, attention makes a query, a key and a value for each token. A new token's query is compared with the keys of every token up to it, and it gathers their values. Without a cache, every step runs the whole window through the model again and makes every key and value again, even when earlier positions could be reused.",
      "**What is stored:** for each layer, the keys and the values of every token so far, two tensors of shape `(1, H, T, D)`. With the cache, a step runs only the new token: its query, shape `(1, H, 1, D)`, is scored against the cached keys with its own appended, `(1, H, T, D)`, and its own key and value are added to the cache (`torch.cat` along the positions).",
      "**When earlier positions can be reused:** the text fits the window and attention is causal. A token's key and value come from its own vector in that layer, which depends only on it and the tokens before it, since no position can see a later one. Appending a token leaves earlier positions unchanged in this case. GPT built without the causal mask always recomputes the window because earlier attention outputs can depend on the new token.",
      "**What it costs:** memory. The cache holds `2 × n_layer × T × n_embd` numbers, growing by `2 × n_layer × n_embd` with every token; at 4 bytes a number, a 6-layer model 384 wide needs about 18 KB per token. It grows with every token and with every layer, so long texts in deep, wide models need a great deal of it, though the weights themselves usually still take more.",
      "**Timing and tokens.** Reuse and recomputation follow the same model calculation. Rounding can differ, which can change a pick. The race reports the measured work and whether both runs wrote the same tokens.",
      "The row of cells shows the step chosen above: each cell a position the model read, *computed* this step or *reused* from the cache. The first step of a request has an empty cache and computes the whole text; later steps compute just the newest position while the cache is reused. Each Next token is a request of its own, and the cache lasts only for one request, so a single step always computes everything: Run 20 and the race show the reuse.",
      "**Past the context:** once the text is longer than `block_size`, the model reads only the last `block_size` tokens, and the window slides along by one each step. Retained tokens move to earlier position rows when position embeddings are enabled. Even with positions off, dropping the oldest token can change later layers' inputs. The sampler recomputes the whole sliding window and the cell row shows no reuse.",
      "Try a length that runs past the context and compare the measured times and position counts.",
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
      "The attention steps are for one head at a time: choose it with the head picker. Above the steps, the flow view draws the whole pass at once: the attention of every head from the chosen token, and how long the stream is and the sizes of the attention and MLP outputs. Choosing a part of it opens its step. A model trained with a *Break it* switch on is followed as it was built: a part it was built without has no step, and the panel names what was left out.",
      "Try the first token of the prompt, which (with the causal mask) can attend only to itself, and then the last; or the same token at an early checkpoint and a late one, to see the scores sharpen.",
    ].join("\n\n"),
  },
  walk_embeddings: {
    title: "Embeddings: from a token id to a vector",
    body: [
      "The token's id picks one row of the token table `tok_emb`, shape `(V, C)`: `C` learned numbers that stand for that token wherever it appears. Its position picks a row of the position table `pos_emb`, shape `(block_size, C)`, the same for every token at that position. Their sum, `x = tok + pos`, starts the residual stream: `(B, T, C)` in the code, for a batch of `B` prompts of `T` tokens (here one prompt, so `B = 1`), and `(C,)` for the token followed here.",
      "The position vector gives attention a direct signal about where a token stands. Without position embeddings, the stream starts from the token vector alone. If the causal mask is on, a token's place still changes which tokens it can see. With both switches off, every position can see the same tokens and attention has no position signal.",
      "With weight tying (on unless its switch was turned off) the same token table is used again at the very end, to score every possible next token.",
      "Try a token at the first checkpoint and at the last: every table starts as small random numbers (a spread of 0.02), so early vectors are short and say little.",
    ].join("\n\n"),
  },
  walk_attention: {
    title: "Attention: gathering from the tokens before",
    body: [
      "Each block starts with attention. When layer norm is on, `ln_1` subtracts the stream's mean, divides by `sqrt(variance + epsilon)` and applies a learned scale and shift. Attention reads this normalised copy (pre-norm). One linear layer, `qkv`, makes a query, a key and a value, `C` numbers each, split into `H` heads of `D = C / H`.",
      "For the chosen head, the token's query is compared with every token's key: `scores = q @ kᵀ / √D`, one score per token, shape `(T,)` for this token. With the causal mask on, later tokens get a score of minus infinity and zero weight. With the mask off, later tokens are visible too. Softmax turns the scores into weights that sum to 1.",
      "The head's output is the weighted sum of the tokens' values, `D` numbers. The `H` heads' outputs side by side make `C` numbers again, mixed by `proj` into the attention output, which is added to the stream: `x = x + attn_out`. In a model built without residual connections it replaces the stream instead.",
      "Try a head whose weight piles onto one token, and follow that token's value into the head's output; then compare, in the add step, the length of what attention adds with the length of the stream.",
    ].join("\n\n"),
  },
  walk_mlp: {
    title: "The MLP: each token on its own",
    body: [
      "After attention, the MLP works on each token without looking at the others. If layer norm is on, `ln_2` normalises the stream before the MLP. Then `fc` widens its `C` numbers to `4C`; GELU keeps positive numbers almost as they are and squashes negative ones to 0 or just below; `proj` brings the `4C` back to `C`. With residual connections on, the model adds the result to the stream, `x = x + mlp_out`. With them off, the result replaces the stream.",
      "Without a bend like GELU in the middle, two linear layers would be no more powerful than one. Each of the `4C` widened entries is a neuron; the GELU step counts how many are active (above 0) for this token.",
      "A model built without MLPs has none of these steps: each of its blocks is attention alone.",
      "Try a common token and a rare one, and compare how many neurons each leaves active and how much each MLP adds to the stream.",
    ].join("\n\n"),
  },
  walk_unembed: {
    title: "Unembedding: from the stream to next-token odds",
    body: [
      "After the last block, the model applies the final layer norm `ln_f` if enabled. The output projection `head` turns its `C` numbers into one score (a *logit*) for each of the `V` tokens: `logits = head(x)`. With weight tying the projection's matrix is the token table itself, so each score is the dot product of the stream with that token's own embedding.",
      "Softmax makes the scores probabilities that sum to 1, `probs = softmax(logits / temperature)`, here at temperature 1: the model's own odds, before any temperature or top-k a generation adds. The step shows the 50 highest; the shape `(V,)` is the whole.",
      "Try a prompt that stops part-way through a common word, where the next token should be clear, and see how much of the probability the top token takes.",
    ].join("\n\n"),
  },
  attribution: {
    title: "Attribution: what each part pushed into one score",
    body: [
      "The residual stream at the chosen token is a running sum. The embeddings put in the first vector: the token's vector, plus its position's in a model with position embeddings (a model built without them starts from the token's vector alone); then, in each block, every attention head adds its output (its `D` mixed values through its own slice of the output projection `proj`), `proj` adds its bias, the same for every token (the *attention bias*), and the MLP adds its output. Add all of these up and you have the final stream `x`, `C` numbers, exactly. That is `(N, C)`: `N` parts, one for the embeddings and, for each of the `L` layers, `H` heads, the attention bias and the MLP (a model without MLPs has none to show).",
      "The last step turns `x` into scores with the final layer norm and the unembedding. The norm takes away the mean, `x − mean(x)`, divides by `sqrt(variance(x) + epsilon)`, multiplies by `weight` and adds `bias`. The server holds the divisor at the value for the whole stream at this token. Each centred part `p − mean(p)` is divided by that same value, multiplied by `weight`, then projected by `@ unembeddingᵀ`, from `(N, C)` to `(N, V)`. The norm's bias goes through once, on its own. Each bar is one part's score for the chosen candidate: its *direct contribution*, how far it pushed that token's score up (to the right) or down (to the left). The parts and the bias add up to the real score, to within rounding, and the panel shows both. In a model built without the final layer norm the stream goes straight to the unembedding.",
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
      "The unit is the *nat*, because the logarithm is the natural one (base e). Multiply by `1 / ln 2 ≈ 1.443` to convert nats to bits. The *perplexity* is `e` to the mean loss. A perplexity of 5 gives the same mean loss as a uniform choice among 5 tokens. Equal probabilities of `1 / V` across the vocabulary score `ln V` per target, the *uniform level*.",
      "For each window the model gives logits `(T, V)`, with `T` positions in that window. `log_softmax` turns each row into log probabilities. For each scored token the lab uses the row immediately before it and takes the negative log probability of the token's actual ID. The first token has no earlier position. In a longer text, windows of length `B` normally start `B // 2` tokens apart and the last window ends at the end of the text. Each scored token uses the earliest window containing it. The lab can read up to 20,000 tokens in one request, or 10,000 when comparing two checkpoints.",
      "**Training text usually scores lower.** Training lowered the loss on text like the training set, so a passage from it is usually less surprising than new text of the same kind. A gap between two texts is not a measure of memorising on its own, though: part of it can be memorising, and part can be that the texts differ in style, topic or length. The panel opens with a sample of the held-back validation split. Choose the training opening to compare it with a sample the run could learn from. A short run may never have read those exact words because it trains on windows drawn at random. The same goes for private writing: a model can learn a passage well enough to repeat it, so if one trained on private notes finds a passage of them unusually unsurprising, compared with similar writing it never saw, treat that as a warning sign before sharing it, not as proof either way.",
      "Comparing with another checkpoint of the same run shades each token by the later checkpoint's surprise less the earlier's: below 0, training made that token less surprising. With another run, it is that run's surprise less this one's. If the two models have different context lengths they read the text in different windows, so part of a difference can be one of context, not of what was learnt.",
      "Try the training text's opening against a passage of your own in the same style and of similar length; then compare an early checkpoint with the latest and see which tokens training made easy first.",
    ].join("\n\n"),
    excerpt: "loss",
  },
  neurons: {
    title: "Neurons: what makes one fire",
    body: [
      "Each block's MLP widens every token's `C` numbers to `4C` with `fc`, bends each of them through GELU and narrows them back with `proj`. Each of the `4C` numbers after GELU is one *neuron*'s activation at that token, `(T, 4C)` per layer for a prompt. GELU is above 0 exactly where its input is, and never below about −0.17, so here a neuron *fires* when its activation is above 0. Neuron `n` contributes its activation times column `n` of `proj`'s weight to the MLP output, a vector of shape `(C,)`.",
      "To see what a neuron responds to, the lab builds an *index* of one checkpoint. First the run's training text is cut into its tokens (unless that was done before: the tokens are kept for next time); then a fixed sample of it is read, up to 2,000 windows of the model's context and at most 256 tokens each, drawn with a fixed seed (fewer for a short text or a large model; the status says how many). For every neuron of every layer it keeps the 12 windows where it fired highest, one example per window, and its *firing rate*: the fraction of every position read where it was above 0. It runs in the background, one index at a time across the lab. Stop building ends the selected build after the current operation. A completed index is kept beside the checkpoint. Order the full layer by firing rate to find neurons that fired rarely or often in these sampled positions.",
      "A passage is shaded by the neuron's activation at each token: stronger colour for more, from 0 up to its highest activation in the passages shown; tokens at or below 0 take the faintest step. The index normally stores passage rows at half precision and keeps the peaks separately at 32-bit precision. If a selected row exceeds the half-precision range, subsequent rows use 32 bits. The projection tables read one unit of a neuron's output column through the token output weights. With final layer norm on, the readout centres the column, applies the learned scale and holds the positive divisor at one. With the norm off it projects the raw column. This omits later computations. Without residual connections an earlier block has no direct additive path to the final stream.",
      "**What the passages do not show.** They show what excites the neuron most, not everything it does: it has smaller activations elsewhere too, and a zero or negative one where it does not fire. A negative activation can still contribute to the MLP output. Most neurons respond to several unrelated things (they are *polysemantic*), all the more in a model this small, which has few neurons for everything it learns, and many have no tidy meaning at all. And the sample is at most about half a million tokens of the training text, so a rare trigger may never come up in it. Read the passages yourself; a few that share a word do not make a neuron a detector of that word.",
      "If the activation was never above zero at the sampled positions, there are no positive passages to show. Other texts may activate the neuron. This sample alone cannot establish that a neuron is *dead*.",
      "Try choosing a token in the prompt and opening the neuron most active there: do its passages share anything with your token? Then open the walkthrough's GELU step for the same block, which counts how many neurons fire at that token.",
    ].join("\n\n"),
    excerpt: "mlp",
  },
  reproduce: {
    title: "Reproducing a number in Python",
    body: [
      "The program opens the lab’s data folder with `modellab.lab`. The path and run id are filled in. The line headed **What it prints** names the figures you can check against the panel.",
      "The calculation runs on the CPU. You may see small differences from a training evaluation that ran on a GPU. Step through uses the original draw’s seed, sampling settings and cache behaviour. A saved sample can also be read directly from the evaluation that recorded it.",
      "**What to try.** In a program with a chosen position `p`, change it to the index of another token in the prompt. Run the calculation again and compare it with the same token in the panel.",
    ].join("\n\n"),
  },
};
