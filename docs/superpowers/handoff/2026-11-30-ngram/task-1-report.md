# Task 1 report

## Core interface

- `fit_counts(chunks, order=…, alpha=…, vocab_size=…, progress=…, should_stop=…)`
  consumes ordered ID chunks once. It carries the history through empty chunks and
  read boundaries. It reports `FitProgress(training_tokens, context_count, pair_count)`
  after each non-empty chunk and raises `FitCancelled` on Stop. Counting checks
  before the first read, between reads and every 2,048 IDs within a long read.
  The caller owns the input resource and must supply the training split alone.
- `CountModel(order, alpha, vocab_size, training_tokens, rows, pair_count)` holds sparse
  `CountRow(total, counts)` records keyed by tuples of one or two IDs. `context_count`
  is the number of rows. Both summary counts include both history lengths for trigrams.
  Distinct pairs count each observed history–target combination once. The row totals
  sum to `N-1` for bigrams and `(N-1)+(N-2)` for trigrams. The same expressions bound
  distinct pairs. Storage can reconstruct the model from checked rows and metadata.
- `inspect(ids, candidate_id)` returns `history_ids`, `row_total`, `candidate_id`,
  `candidate_count`, `alpha`, `vocab_size`, `numerator`, `denominator`, `probability`,
  and up to 20 `candidates` with `id`, `count` and `probability`. Equal counts rank by
  ascending ID. A separately selected candidate may lie outside the bars.
  `probability(history, target_id)` computes the same fitted probability in double
  precision. A trigram with a one-ID prompt uses its bigram row. An unseen full
  history has a uniform distribution. Both methods require a non-empty history.
- `continuation(model, tokeniser, ids, …)` streams `index`, `history_ids`,
  `token: {id, text}`, `fitted_probability` and `sampled_probability`. It gives
  double-precision `log(count + alpha)` scores to the shared PyTorch adjustment
  and sampler, with a private CPU generator. Top-k retains the lowest IDs at its
  tie boundary. Greedy sampling chooses the lowest ID among equal maximum scores.
  The default is 256 draws. Python callers can request more or stop between draws.
- Consumers can append each chosen ID to the original prompt IDs and decode the
  complete sequence together. Byte-pair display pieces can hold partial UTF-8.
  In the regression, individual pieces display `�` and `�`, while exactly
  `[97, 195, 169]` decodes to `aé`. Encoding that text makes the different sequence
  `[97, 256]`. A streamed step has one new ID and at most two history IDs.

## Focused verification

The pre-implementation run failed during collection because `modellab.ngram`
was absent. The first implementation passed 45 cases. A further red run
caught boolean temperature acceptance, overflow during huge temperature
validation and an unhelpful overflowing seed error. After correcting those
cases, `cd server && UV_CACHE_DIR=<writable temporary directory> uv run --offline
--no-sync pytest tests/test_ngram_core.py` passed all 56 cases in 1.85 seconds.
The cache override was needed for the installed local environment. No sync,
download or server listener was used.

The suite covers independently calculated rows, every partition of the
six training IDs in both orders, real unsigned NumPy shards, cancellation,
positive finite probabilities at alpha 0.000001, 1 and 1,000 with 8,192 IDs,
out-of-chart candidates, seeded draws from independently fitted copies,
temperature and stable top-k, true byte-pair decoding, Stop, and a 4,097-draw
local call. Task 3 owns the interactive limit and rejection test. The controller
owns the full repository gates and independent review.

## Capacity measurements

On 30 November 2026 the installed arm64 macOS 15.6.1 environment ran each
case in a fresh supervised Python 3.15.2 process. The supervisor watched RSS
every 10 ms and killed the child above 1,342,177,280 bytes (1.25 GiB). It also
enforced 70 seconds wall time and the child used a 65-CPU-second soft limit.
Tokeniser preparation had 180 seconds wall time and a 170-CPU-second soft
limit. Numerical libraries used one thread. Peak RSS in the fit tables is the
child's operating-system high-water mark, including imports, encoding and
the separate validation scan. Times cover only the stated work. Each case ran
once. Raw logs and the scratch harness are in
`/private/tmp/modellab-ngram-core.ZR17Tx/`.

The training corpus came from local Git objects at Outpost revision
`2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. The harness enumerated regular
Markdown blobs under `docs/` only and joined the 91 files in path order
using the lab's two-newline separator. Their 1,289,315 source bytes became
1,289,495 logical UTF-8 bytes. The joined SHA-256 was
`9040b73863521a2671cba0747465d137a4461297b87bb39eed8ca3d6ad5e04c4`.
Every training file and encoded training ID entered each fit. The lab's independent 19,779-byte
`sample.txt` served as a local validation workload. It entered the validation
reader only. Both streams were prepared as uint32 arrays, read in 32,768-ID
chunks and used alpha 1. Column values labelled train / val refer to the
separate streams.

| Tokeniser and order | Vocabulary | Train / val IDs | Train / val encoded bytes | Contexts | Distinct pairs | Encode s | Fit s | Child wall s | Peak RSS bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Character bigram | 178 | 1,286,865 / 19,779 | 5,147,460 / 79,116 | 177 | 4,759 | 0.058 | 0.512 | 0.803 | 80,855,040 |
| Character trigram | 178 | 1,286,865 / 19,779 | 5,147,460 / 79,116 | 4,936 | 37,093 | 0.058 | 0.745 | 1.043 | 81,739,776 |
| Byte-pair bigram | 1,024 | 540,245 / 7,834 | 2,160,980 / 31,336 | 930 | 66,344 | 1.380 | 0.225 | 1.821 | 77,086,720 |
| Byte-pair trigram | 1,024 | 540,245 / 7,834 | 2,160,980 / 31,336 | 67,274 | 310,627 | 1.383 | 0.375 | 1.979 | 102,563,840 |

Stock byte-pair tokeniser training to 1,024 entries completed separately in
45.671 seconds wall at 109,871,104 bytes peak RSS. Stock training to a
requested 8,192 entries hit the CPU ceiling after 170.600 seconds wall,
reporting its 3,072nd merge at 163.847 seconds. Its highest sampled RSS was
151,552,000 bytes. The exact corpus fit used the completed 1,024-entry stock
tokeniser. Maximum-vocabulary counting and continuation used the defined
high-diversity fixture below. Stock 8,192-entry tokeniser training and
full-corpus fits with that stock vocabulary remain unverified.

Larger natural workloads used prefixes of repeated pinned corpus text for
training and repeated `sample.txt` for validation. The character vocabulary
stayed fixed at 178. Seeded high-diversity workloads drew uint32 IDs uniformly
from 0–8,191 with NumPy PCG64 seeds 42 for training and 43 for validation.
The latter have ID input bytes only. The validation scan scores each held-back
target from index 1 via the core probability, separate from fitting and ahead
of the later lesson's fixed target-range policy.

| Fixture | Train / val source bytes | Train / val IDs | Train / val ID bytes | Contexts | Distinct pairs | Fit s | Validation scan s | Child wall s | Peak RSS bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Natural character | 250,721 / 62,500 | 250,000 / 62,500 | 1,000,000 / 250,000 | 3,131 | 18,832 | 0.143 | 0.069 | 0.434 | 61,341,696 |
| Natural character | 1,002,023 / 250,000 | 1,000,000 / 250,000 | 4,000,000 / 1,000,000 | 4,372 | 31,253 | 0.576 | 0.285 | 1.124 | 87,113,728 |
| Natural character | 2,004,254 / 500,000 | 2,000,000 / 500,000 | 8,000,000 / 2,000,000 | 4,936 | 37,094 | 1.169 | 0.569 | 2.063 | 110,247,936 |
| High diversity, vocabulary 8,192 | — | 250,000 / 62,500 | 1,000,000 / 250,000 | 257,723 | 499,530 | 0.288 | 0.072 | 0.647 | 180,535,296 |
| High diversity, vocabulary 8,192 | — | 1,300,000 / 325,000 | 5,200,000 / 1,300,000 | 1,295,520 | 2,587,324 | 1.833 | 0.405 | 2.532 | 648,380,416 |
| High diversity, vocabulary 8,192 | — | 2,000,000 / 500,000 | 8,000,000 / 2,000,000 | 1,978,565 | 3,970,369 | 3.018 | 0.643 | 3.981 | 1,003,110,400 |

The matrix reached the requested 2,000,000 training and 500,000 validation
IDs within the counting process budget. At that size the high-diversity fit
used about 957 MiB, compared with about 105 MiB for natural text. This makes
distinct histories and pairs material to the interactive memory ceiling.
As a candidate interactive fit boundary, start persistence measurements at
1,300,000 training and 500,000 validation IDs, then test 2,000,000 / 500,000
with save, reload and export. The candidate training cap admits the exact
corpus with either tokeniser used above. Task 3 will measure the complete
memory and disk cost and set the interactive limits with headroom. Its loader
and writer should avoid holding a second complete representation of the count
table alongside the live model. The web service should check source bytes
before encoding and full split lengths after opening the readers and before
counting. Python fits use no interactive ceilings.

## Continuation measurements

See the review correction below for the timings and stream sizes with the
double-precision draw.

The final harness timed from stream creation after loading the model and
PyTorch. It included compact UTF-8 `data:` framing for the prompt, one event
per draw, and one final event with all IDs and exact decoded text. Timings
exclude HTTP transport and browser rendering. Each process reused its fitted
model as the generation budget increased, so later rows include warmed tensor
operations. The two smaller vocabularies use the full-corpus trigram fits and
the prompt `The Outpost documentation`. The 8,192-entry case uses the
2,000,000-ID high-diversity fit, seeded training IDs as its two-token prompt,
and a real lab byte-pair tokeniser with 7,936 constructed distinct two-byte
merges. All use alpha 1, seed 42, temperature 1 and one CPU thread.

| Vocabulary | Top-k | Draws | First token ms | Total stream s | Stream bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 178 | All | 256 | 0.554 | 0.006913 | 42,164 |
| 178 | All | 4,096 | 0.054 | 0.097971 | 675,521 |
| 1,024 | All | 256 | 0.640 | 0.008283 | 39,668 |
| 1,024 | All | 4,096 | 0.058 | 0.119693 | 635,399 |
| 8,192 | All | 256 | 0.796 | 0.025626 | 41,232 |
| 8,192 | All | 4,096 | 0.135 | 0.380612 | 662,576 |
| 8,192 | 40 | 256 | 0.340 | 0.056857 | 37,828 |
| 8,192 | 40 | 4,096 | 0.267 | 0.894172 | 608,255 |
| 8,192 | 8,191 | 256 | 0.237 | 0.053942 | 42,866 |
| 8,192 | 8,191 | 4,096 | 0.258 | 0.845116 | 689,503 |

The maximum-vocabulary process reached 1,199,259,648 bytes sampled peak
RSS (about 1,144 MiB). This includes model fitting, the live high-diversity
count table and the PyTorch runtime. The first ranking version took
7.669 seconds for 4,096 draws with top-k 8,191. Stable sorting of the integer
counts in a CPU tensor brought the case to 0.845 seconds with the same
tie policy and event sizes. The final focused core and shared sampler check,
`uv run --offline --no-sync pytest tests/test_ngram_core.py tests/test_sampling.py`,
passed 73 tests in 1.68 seconds.

Use 256 as the adjustable default and 4,096 as the proposed interactive
maximum. The largest measured stream was 689,503 bytes. Long byte-pair
pieces and prompts can increase payload bytes, so Task 3 should verify
actual HTTP stream bytes and bound prompt and expanded tokeniser data.
It also owns Stop on client disconnect, the 4,097-request refusal and the
complete fit/save/reload/export memory, time and disk measurements.

## Files changed

- `server/modellab/ngram/__init__.py`
- `server/modellab/ngram/core.py`
- `server/tests/test_ngram_core.py`
- `docs/superpowers/handoff/2026-11-30-ngram/task-1-report.md`

## Review correction 1

The uncentred logarithms for the worked large-alpha case were both
34.538776394910684, although the fitted probabilities were
0.4999999999999997 for ID 0 and 0.5000000000000002 for ID 1. Greedy
continuation chose ID 0 with the full vocabulary and ID 1 with top-k 1.
For alpha at least 1, the continuation now calculates the equivalent
centred scores as `log1p(count / alpha)`. Subtracting the common
`log(alpha)` before rounding preserves the small score differences.
For alpha below 1, `log(count + alpha)` avoids division overflow at
very small alpha. The fitted probability calculation is unchanged.

The installed PyTorch returned 0.49625658988952637 for the first default
draw at seed 0 and 0.9700530018065531 for the first float64 draw. The
float32 grid near that latter value skips a constructed interval about
one billionth wide. The shared `sample` accepts a keyword-only `draw_dtype`
option. Its default remains PyTorch's default random dtype, which keeps
existing GPT draws. N-gram continuation requests float64. Its regression
chooses ID 2 from a uniform three-ID fit at seed 0, and the sampler regression
hits the narrow interval using the real seed 0 draw.

All three commands ran from `server/`.

```sh
UV_CACHE_DIR=$(mktemp -d /private/tmp/ngram-uv.XXXXXX) uv run --offline --no-sync pytest tests/test_ngram_core.py tests/test_sampling.py
UV_CACHE_DIR=$(mktemp -d /private/tmp/ngram-uv.XXXXXX) uv run --offline --no-sync pytest tests/test_ngram_core.py -k greedy_follows_the_count_order
UV_CACHE_DIR=$(mktemp -d /private/tmp/ngram-uv.XXXXXX) uv run --offline --no-sync pytest tests/test_ngram_core.py tests/test_sampling.py
```

The red run took 1.76 seconds with 3 expected failures and 75 passing
cases. It confirmed the wrong greedy token without top-k, the float32
choice in n-gram continuation and the missing precision option. The
isolated greedy rerun after centring passed both top-k cases in 1.49
seconds. The final run passed all 78 focused cases in 1.67 seconds,
including the assertion for the existing seeded sampler default.

The continuation matrix below replaces the earlier stream measurements.
It used the same single-CPU supervisor, seed, prompts, fixtures, resource
limits and event framing. The logs are
`/private/tmp/modellab-ngram-core.ZR17Tx/generation-*-review1.log`.

| Vocabulary | Top-k | Draws | First token ms | Total stream s | Stream bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 178 | All | 256 | 0.590 | 0.006828 | 41,842 |
| 178 | All | 4,096 | 0.055 | 0.088914 | 675,399 |
| 1,024 | All | 256 | 0.610 | 0.007965 | 39,591 |
| 1,024 | All | 4,096 | 0.057 | 0.117277 | 634,833 |
| 8,192 | All | 256 | 0.667 | 0.024997 | 41,139 |
| 8,192 | All | 4,096 | 0.126 | 0.382983 | 662,316 |
| 8,192 | 40 | 256 | 0.323 | 0.055742 | 38,092 |
| 8,192 | 40 | 4,096 | 0.245 | 0.893460 | 608,356 |
| 8,192 | 8,191 | 256 | 0.271 | 0.055539 | 42,833 |
| 8,192 | 8,191 | 4,096 | 0.245 | 0.860343 | 689,466 |

The maximum-vocabulary child reached 1,195,802,624 bytes sampled peak RSS,
including fitting and the PyTorch runtime. The largest corrected stream
was 689,466 framed bytes, and the slowest completed in 0.893460 seconds.
The measured proposal remains a 256-draw default and 4,096-draw maximum.

This correction changed `server/modellab/ngram/core.py`,
`server/modellab/model/sampling.py`, `server/tests/test_ngram_core.py`,
`server/tests/test_sampling.py` and this report.
