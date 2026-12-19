# Predict the next token by counting

If a letter sequence ends in `ab`, what usually comes next? One way to predict is to find every time `ab` occurred in training and tally the following letters. The table of tallies **is** the fitted model. Given a prompt, look up its last few tokens and turn those counts into probabilities. You can learn what a more complicated predictor adds by measuring both on the same examples. [Open N-gram lab](http://127.0.0.1:8321/ngram)

## Fit a table

In **Datasets**, prepare some text. In **Tokenisers**, train a character or byte-pair tokeniser on that dataset. In **N-gram lab**, choose both, select an order and smoothing amount, then choose **Fit counts**. The page reports the actual number of training tokens, distinct histories, distinct history–target pairs, counting time and saved bytes. Reload a saved model to use its original tokeniser and counts.

A **bigram** predicts from one preceding token. A **trigram** predicts from two and also stores one-token rows for prompts that have only one token. The history moves one place after each observation. The validation split stays separate. Each split is a flat stream: the lab joins document parts with two newlines, so the model can learn transitions into and out of a blank line. Reading across an encoded file boundary carries the history forward. Check the dataset's recorded split rule for how its parts were chosen.

```mermaid
flowchart TD
  accTitle: Counting and prediction
  accDescr: Fitting slides over training IDs and increments a row for each history and next ID. Prediction encodes a prompt, looks up its final history in that saved table and reads a probability. Held-back IDs go only to scoring.
  A[Training IDs] --> B[Slide history along the split]
  B --> C[Add one to the observed next ID]
  C --> D[Save sparse rows]
  P[Prompt IDs] --> H[Take the final one or two IDs]
  H --> R[Look up a row]
  D --> R
  R --> S[Read probabilities]
  V[Held-back IDs] --> E[Score their actual next IDs]
  S --> E
```

The Python example below uses 27 training letters, `ab` repeated 13 times followed by `a`. The held-back letters are `baa`. Its character tokeniser has three IDs, 0 for unknown, 1 for `a`, 2 for `b`. The first five training letters show three overlapping trigram observations.

```text
a b a b a
└─┘ ↑          ab → a
  └─┘ ↑        ba → b
    └─┘ ↑      ab → a
```

Across all 27 training letters, `ab → a` occurs 13 times and `ba → b` occurs 12 times. The one-token rows also count the 26 adjacent pairs. The four distinct rows therefore contain four distinct history–target pairs, however many times each recurs. [Live counting excerpt](http://127.0.0.1:8321/api/source/ngram_fit)

## From a count to a probability

Choose a prompt and a candidate token ID, then **Inspect counts**. Read the row total and the candidate's count. The bars rank up to 20 candidates. You can inspect any vocabulary ID, including a token outside the bars.

**Add-k smoothing** adds the same positive amount, called alpha, to every candidate before dividing. For history *h*, next token *t* and vocabulary size *V*, the fitted probability is `(count(h,t) + alpha) / (row total + alpha × V)`. The extra amount is used in the calculation. The saved observations are still integer counts.

| Worked row after ab, alpha 1 | Count | Count + alpha | Probability out of 16 |
| --- | ---: | ---: | ---: |
| Unknown (ID 0) | 0 | 1 | 1/16 = 6.25% |
| a (ID 1) | 13 | 14 | 14/16 = 87.5% |
| b (ID 2) | 0 | 1 | 1/16 = 6.25% |

Every token has a chance and the fractions sum to one. A larger alpha pulls the distribution towards equal chances. For example, with alpha 2 the chance of `a` drops to 15/19 (78.95%). This bias helps a model handle missing observations, but it can also give common continuations too little probability. Larger vocabularies receive more total added mass at the same alpha. [Live probability excerpt](http://127.0.0.1:8321/api/source/ngram_probability)

```mermaid
flowchart TD
  accTitle: Seen and absent histories
  accDescr: The worked trigram finds thirteen observations after ab and none after aa. With alpha one each row adds one for each of three IDs. The chance of a is fourteen sixteenths after ab and one third after aa.
  H[Take the exact history] --> R[Read its count row]
  R --> A[ab has total 13]
  R --> B[aa has total 0]
  A --> C[For a add 1 to 13 and divide by 16]
  B --> D[For any ID add 1 to 0 and divide by 3]
```

An **unseen candidate** in a known row gets `alpha / (row total + alpha × V)`. An **unseen history** has row total zero, giving every ID `1/V`. Try the full prompt `aa`. The trigram has never seen that pair, although it knows what tends to follow a single `a`. Some systems use **backoff**, consulting a shorter history when the full one is absent. This model uses the uniform row in that case. A prompt consisting of just `a` genuinely has only one preceding token, so the stored one-token row applies.

## Draw a continuation

A prediction gives chances. A draw uses those chances to pick one ID. Temperature changes how concentrated the sampling distribution is. Top-k restricts the choice to its highest-ranked IDs and renormalises their probabilities. IDs with the same count as the k-th are all kept, so more than k can remain: after an unseen history every count is 0 and top-k keeps every ID. At temperature zero the model makes a greedy pick, and equal maxima favour the lowest ID. Seed and sampling settings can change the text you see while preserving all recorded counts and fitted probabilities.

```mermaid
flowchart TD
  accTitle: Drawing from a saved row
  accDescr: The saved row supplies fitted probabilities. Temperature and top-k determine sampling probabilities. A seeded draw selects one ID, appends it and supplies the next history.
  A[Fitted row] --> B[Adjust chances for this draw]
  B --> C[Pick one ID using the seed]
  C --> D[Append the exact ID]
  D --> E[Read the new final history]
  E --> A
```

**Continue text** uses an adjustable budget, default 256 new tokens. **Stop** ends the current generation. The model always reads at most one or two preceding IDs, even on draw 256. Keep the exact IDs for a second continuation: decoding a byte-pair sequence and encoding its text again can produce a different sequence. For example two individual byte IDs can complete one accented character. Decode the whole joined sequence to display it.

## Compare held-back predictions

**Score N-gram** scores actual next tokens from the original validation split. The model gets the preceding **real** IDs each time, even when its previous guess would have been wrong. Lower mean loss means the model assigned higher geometric-mean probability to the observed targets. A single loss is `−ln(p)` in nats. **Perplexity** is `exp(mean loss)`. Compare like tokenisations: changing the tokeniser changes the unit being predicted.

In the worked validation split `baa`, the first `b` supplies a history. At index 1 the observed `a` has probability 14/16 after `b`. At index 2 the observed `a` has probability 1/15 after `ba`. The two losses are about 0.134 and 2.708 nats. Their mean is **1.421 nats per target**. The target IDs are 1, 1. The CLI below prints their digest and both individual losses.

To compare with a neural model, train a **causal GPT** on the same dataset and tokeniser, save a step, select that run and step and choose **Compare on the same targets**. The lab verifies both split texts, the tokeniser bytes, the ordered train and validation IDs, and the selected step's recorded evidence. Each score uses validation indices **1 through 128 inclusive**, or through the final token if it comes earlier. Index 0 has no earlier token. All three share a SHA-256 digest of the ordered target IDs written as unsigned 32-bit little-endian integers.

```mermaid
flowchart TD
  accTitle: Three scores for one target
  accDescr: Each branch predicts the same held-back target. The count model and short-history GPT get identical recent IDs. A second pass through the same GPT gets as many earlier IDs as its saved context allows. Each policy averages its own target losses.
  I[Target at index i] --> H[Previous one or two real IDs]
  H --> N[N-gram short history]
  H --> G[GPT short history]
  I --> L[Up to the saved GPT context]
  L --> F[Same GPT with native history]
  N --> M[Compare mean nats on the same targets]
  G --> M
  F --> M
```

The first pair asks how the predictors use **equal evidence**. Comparing the two GPT scores asks what changed when this same step saw more history. Each policy uses only the available prefix. A trigram's first prediction has one preceding token. The example rows show the target ID, actual history lengths and individual losses so you can inspect an outlier. GPT training charts draw sampled windows during training and measure a different workload. Sampling temperature, top-k and seed play no part in this score. [Live scoring excerpt](http://127.0.0.1:8321/api/source/ngram_score)

## Why keep a counting baseline?

An engineer assessing a next-word suggestion system can count recurring local phrases first. This gives a reproducible score, cheap predictions for a small vocabulary and a row to inspect when a suggestion fails. A trigram treats each ordered pair as a separate history. One changed word can erase the entire row's evidence. A neural model uses shared embeddings and weights across many histories. It can learn a useful pattern from related examples and use a longer qualifier, but whether that helped on this text is a measurement.

For an Outpost experiment, distinguish the **documentation** checked out as files, a **local folder** of your selected documents and **Outpost MCP**. The MCP source captures selected passages returned by a running Outpost server with their saved provenance. Later edits and unselected parts of the library are outside that capture. A good next-token score or a fluent continuation says little about whether a reply answers a question correctly or cites the right passage. For document answers, evaluate held-back questions, retrieval and supporting citations separately. [Data sources and provenance](../data-pipeline.md) · [Training and fine-tuning](../real-world/training.md)

## Reproduce outside the app

From the repository root, use the installed Model lab Python environment. This example imports the lab's actual fitter, sampler, score calculation and validated file reader. It runs locally without a browser or server. The default command creates its worked dataset, saves a portable model, reopens it and prints JSON with a seen row, an absent row, four seeded draws and the held-back scores.

```sh
cd server
PYTHONPATH=. uv run --offline --no-sync python ../examples/ngram_baseline.py
```

For your own model, choose **Export model**. Run the command below from `server/`, as above. Substitute your downloaded filename, the exact prompt IDs, candidate ID and sampling settings from the page. This command inspects and continues the file's saved counts and frozen tokeniser.

```sh
PYTHONPATH=. uv run --offline --no-sync python ../examples/ngram_baseline.py \
  --model /path/to/export.json --prompt-ids 1 2 --candidate 1 \
  --seed 0 --temperature 1 --draws 4
```

Use `--top-k 5` if the page restricted the draw to five candidates. For private exports use `--draws 0` to inspect or evaluate. Add `--confirm-private` only when you want to generate text that could repeat private writing.

To repeat **Score N-gram**, add `--lab-data /path/to/original/lab/data`. This rechecks the original dataset, tokeniser and both encoded splits before scoring the exported rows. The export by itself contains counts and input fingerprints. The target IDs for evaluation come from the matching original files. Compare `evaluation.target_id_sha256`, the range and the mean loss with the page. For a fresh private test, the example suite makes an app export, deletes its catalogue model, opens the download in another Python process, then checks both draw probabilities, exact decoded IDs and the full score against the API. [Runnable example](../../examples/ngram_baseline.py) · [Example tests](../../server/tests/test_examples.py)

## Change one thing

Run these on the worked example from the same directory or repeat each pair with one fixed dataset and tokeniser in the app.

1. **Order.** Keep alpha 1, prompt IDs `1 2`, candidate 1 and seed 0. Compare `--order 2` and `--order 3`. Read the retained suffix and the held-back mean. The two predictors can agree after `ab` yet differ on the held-back second `a`. Trace the history for that target.
2. **Smoothing.** Keep order 3 and prompt `1 2`. Change only `--alpha 1` to `--alpha 2`. Predict the candidate 1 count and probability, then check for 13 observations in both tables and probabilities 14/16 and 15/19.
3. **Sampling.** Keep the same fitted model, prompt, temperature 1, seed 0 and four draws. Compare the default unrestricted draw with `--top-k 1`. The first chosen token after `ab` is `b` in the unrestricted worked run and `a` with one candidate. Inspect the fitted probabilities and held-back mean in both runs.

**Absent-history check.** Use order 3, alpha 1 and `--prompt-ids 1 1 --candidate 2`. Expect count 0, row total 0 and probability 1/3. Then shorten only the prompt to `--prompt-ids 1`. The candidate `b` now has count 13 and probability 14/16. These two requests expose the difference between a missing full row and an available short history.

## How much fits?

These are **single local measurements** taken on 30 November 2026 with arm64 macOS 15.6.1, Python 3.15.2 and one numerical-library thread. A supervisor observed each fresh process and stopped it above 1.25 GiB resident memory (RSS). Counting runs had 70 seconds wall time, full persistence runs 180 seconds and GPT comparisons 60 seconds. Separate timings below describe different work. Larger machines, different files or a busy computer can give different results.

### Counting and saving

Each fitted row exists only when its history has occurred. Repetition reuses a row. A long, varied stream can add many new histories and target entries. The following two core fits both used **2,000,000 ordered training IDs**, 500,000 separate validation IDs, order 3 and alpha 1. Training IDs were read in chunks of 32,768. Peak memory includes imports, encoding where applicable and a separate validation scan.

| Core fixture | Vocabulary | Distinct histories | Distinct pairs | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Repeated natural documentation, character IDs | 178 | 4,936 | 37,094 | 105 MiB |
| Constructed uniform random IDs, seeds 42/43 | 8,192 | 1,978,565 | 3,970,369 | 957 MiB |

```text
Core fit peak memory, approximately 50 MiB per block
Natural, V=178           ██                    105 MiB
Constructed, V=8,192     ███████████████████   957 MiB
```

The random IDs stress the table. The natural fixture repeats the complete pinned Outpost **documentation** corpus. Its original 91 Markdown files were read in path order from revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`, yielding 1,289,495 UTF-8 bytes with blank-line joins. The separate lab sample supplied 19,779 validation bytes. Here is what fitting the **original corpus once** cost through the service, including source checking, encoding, counting and verified publication. After each fit the process reloaded the saved rows, exported through the API and generated 4,096 tokens. RSS includes the service and its local test client, excluding the separate byte-pair encoder process.

| Full corpus tokeniser | Train / validation IDs | Fit job | Reload / export | Saved bytes | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character, 178 IDs in vocabulary | 1,286,865 / 19,779 | 0.938 s | 0.025 / 0.022 s | 277,025 | 293 MiB |
| Stock byte-pair, 1,024 IDs in vocabulary | 540,245 / 7,834 | 3.157 s | 0.342 / 0.247 s | 3,015,495 | 310 MiB |

Persistence was measured separately with the uniform 8,192-ID vocabulary. At 1,300,000 training and 325,000 validation IDs, fit, checked save, reload and export produced **42,417,150 bytes** at **832 MiB** peak RSS. At 2,000,000 / 500,000 IDs, a higher limit in the isolated measurement process allowed that same sequence of operations to produce 64,703,378 bytes at 1,186 MiB, about 93% of the supervisor ceiling. The app admits up to **1,300,000 training IDs, 500,000 validation IDs, 8,192 vocabulary entries and 4 MiB combined logical UTF-8 source text**. It checks the full splits. A four-byte emoji fixture reached exactly 4 MiB and fit. An accented-text fixture under 4 MiB produced 2,246,948 training IDs and was refused before counting.

The saved artefact can occupy up to 96 MiB. The app checks for 104 MiB free locally and, for separately placed tokens, 8 MiB free at the token location. Tokeniser JSON is limited to 1 MiB, each expanded byte-pair piece to 256 bytes and the combined expanded pieces to 1 MiB. At least *order* training IDs and two validation IDs are needed. If refused, select a smaller source, fewer files or a smaller vocabulary, or free space at the named location. For a too-short split, add enough text for a real held-back target. A fit processes the whole admitted training stream.

### Generating

The 256-draw default is a generation budget you can change. The interactive ceiling is **4,096 new tokens**. A text prompt can use 4,096 UTF-8 bytes and an exact-ID prompt up to 8,192 IDs. Shorten an oversized prompt or request fewer draws. Use Stop while reading a continuation.

With a 4,096-byte prompt, seed 42, all candidates and 4,096 draws, the pinned character model's actual HTTP event stream was 703,955 bytes in 0.923 s. The pinned byte-pair model's was 663,484 bytes in 1.188 s. A **separate** core run with constructed 8,192-entry vocabulary, seed 42 and unrestricted sampling took 0.025 s for 256 draws and 0.383 s for 4,096, including event framing and excluding HTTP and rendering. With top-k 40 it took 0.893 s for 4,096, measured before 6 Dec 2026, when top-k sorted every count; it now keeps ties with the k-th count and has not been timed again. Different token pieces change stream bytes and real browsers add rendering time.

### Comparing a GPT step

The comparison was calibrated on a separate **constructed character fixture**, using 1,023 distinct characters repeated eight times for training and twice for validation, giving vocabulary 1,024 including unknown. Each causal GPT completed one genuine CPU update, batch size 2, seed 0. A fresh process reopened its step and scored the same 128 targets as an order-3, alpha-1 baseline. Job time includes input verification and loading. Each admitted comparison submitted 32 batches across the two GPT history policies. Within each batch, the GPT processes windows of the same length together.

| Saved architecture (layers, width, block) | Estimated GPT work, billions of multiply-accumulates | Score / full job | Peak process RSS |
| --- | ---: | ---: | ---: |
| Tiny (2, 64, 64) | 1.14 | 0.046 / 0.088 s | 275 MiB |
| Small (4, 128, 128) | 8.53 | 0.197 / 0.255 s | 292 MiB |
| Wider Small (4, 176, 128) | 15.18 | 0.282 / 0.347 s | 316 MiB |
| Wider Small (4, 184, 128) | 16.48 | Refused before forward, 0.049 s | 286 MiB |
| Medium (6, 288, 256) | 55.78 | Refused before forward, 0.057 s | 332 MiB |

The app allows a **256 MiB** step file and a **256 MiB** estimated parameter allocation, at most **eight windows** per batch, at most **two million** logit elements and **two million** attention entries per layer per batch, and at most **16 billion** estimated matrix multiply-accumulates across the two GPT scores. This work estimate counts projections and attention matrix products. Per-target sampling, softmax overhead and copies do not enter that estimate.

| If the measurement stops | What to try |
| --- | --- |
| File, shape or work limit | Choose a smaller verified GPT. A weights-only snapshot from the same run can help with file size. For a work limit choose a smaller architecture or score the N-gram alone. |
| Old step has no training evidence, wrong input fingerprints, or causal mask off | Train a new causal reference on the same dataset and tokeniser. Open Train with those selections and explicitly start it. |
| Changed source, tokeniser or encoded data | Reconnect the original files and token location. If you intend to use changed text or vocabulary, fit a new baseline and train a reference on that version. |
| Placed weights pending or unavailable | Reconnect the original weight location. Let a save finish or open Runs for recovery, then repeat the comparison. |
| Damaged saved baseline | Choose a healthy model, or delete the damaged record and fit the source again. |

For the file layout and what survives a reset, see [architecture](../architecture.md) and [Clear the lab](../data-reset.md).
