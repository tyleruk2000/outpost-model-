# N-gram baseline lesson

Status: approved by the owner on 30 November 2026. Ticket `lab-4gh.1.1`, after the
Outpost recorder and before the embedding lab. This is a real saved counting
language model, not a simulated transformer or a generated-output fixture.

## Intent

Make the simplest useful language-model baseline visible: count which tokens
follow a short history, turn counts into probabilities, then sample and test it.
The learner should be able to reproduce every probability, save and reopen a
model, and understand what the comparison with a neural model does and does not
show. Training uses only training data. Validation is held back from fitting.

## Approaches and proposed scope

One option is a second model kind across Train, Runs, Explore and Chat. Inspection
found GPT assumptions in shared interfaces, forms, metrics, chat scripts and the
compatible API. Correct integration is worthwhile but substantially expands this
small baseline slice. In particular, the existing `You: ... Model:` chat script
can consume all the short history and conceal the learner's actual prompt.

The proposed first slice is one **N-gram lab** page, linked from Train, the learning
path and the manual. It uses existing datasets, tokenisers and saved GPT checkpoints,
but keeps its own clearly named baseline artefacts. This preserves existing GPT
behaviour and allows the whole counting lesson to be inspected together. Its count
core, saved format and comparison policy can later support a proper ModelKind.
The broader integration remains a follow-up ticket rather than an implied feature.

## The page

```text
N-gram lab — learn a language model by counting

Dataset → Tokeniser → One or two tokens of history → Fit counts

Saved model: source / tokeniser / training tokens / contexts / size

Enter text → highlight the history actually used
            → observed counts → smoothing → probability bars

Select any next token: count + added mass / row total + added mass
Continue text → actual sampled tokens → inspect each new history

Compare with saved GPT → same held-back targets → labelled scores
```

Start with a bigram (one preceding token); allow a trigram (two). Explain that
the name counts the history plus the next token. Character and byte-pair tokens
both work. The tokeniser remains fixed while counting. Show visible spaces and
newlines and link to the tokeniser's own explanation.

Fit a single deterministic CPU pass over the complete chosen training token
stream. Report real progress in tokens counted, observed contexts, distinct
context–target pairs, elapsed time and saved size. There are no gradients,
optimiser, learning rate or invented neural parameter counts. Cancellation
keeps no usable partial model; restarting begins the pass again. Publish the
complete artefact atomically. Resource bounds must be measured and documented;
reject an input that exceeds them before fitting rather than silently sampling it.

The probability for token `t` after history `h` is
`(count(h,t) + alpha) / (count(h) + alpha * vocabulary_size)`.
Use positive finite add-k smoothing, default alpha 1. Explain the added mass,
its bias, unseen successors and the uniform result for an unseen full history.
Trigrams also retain bigram counts for prompts with only one token. A previously
unseen two-token history does not silently fall back to a shorter learned row.
Display this rule explicitly. An empty prompt asks the learner to enter text.

Continuation starts from the entered tokens themselves. Show the exact retained
suffix, probability bars and selected candidate. Reuse seeded sampling maths
where appropriate; label temperature and top-k as changes to sampling, separate
from the fitted distribution used for evaluation. Explain that this model
continues patterns; it has not been trained to follow instructions. Never add a
hidden chat template. Provide Stop and a visible, justified generation work budget.

## Real data and saved models

Use the existing prepared token streams and recorded provenance. They are flat
streams with ordinary blank-line document separators, not boundary metadata.
Counts may cross those separators; both evaluations follow the same rule. Never
cross training into validation, or treat physical shards/read buffers as document
boundaries. The page and guide explain this limitation.

Keep a versioned local `ngram` collection, distinct from ordinary GPT runs. Save
sparse counts, order, smoothing, actual fit statistics, frozen tokeniser information,
dataset/split/tokeniser fingerprints and schema version. Validate every loaded
record and count; do not execute arbitrary pickle data. A model can continue text
after its source dataset is removed because its tokeniser and counts are retained.
Re-evaluation requires the original matching held-back data.

Provide saved-model selection, reload, explicit deletion and an exact portable
export. Integrate with the existing reset inventory and busy checks. Preserve
original sources and unrelated data. Honour the existing private-data confirmation
behaviour before generating text that might repeat private training content.
No automatic network access or new library dependency is needed.

## A comparison whose conditions are visible

Select a causal GPT checkpoint trained from the exact same dataset and tokeniser
fingerprints. Refuse mismatched or unavailable provenance/data rather than compare
unrelated losses. Explicit evaluation scores the same bounded held-back target
positions, starting at token index 1, with a deterministic target range and digest.
The first token has no preceding context and is excluded. No training or sampling
settings change during this measurement.

New GPT fits must record the frozen tokeniser bytes and canonical ordered training
and validation token-ID digests from the inputs actually opened, bind them to the
saved checkpoint, and verify them when starting queued work or continuing a run.
The baseline records the same evidence at fit time. Validate logical source text
against declared hashes before claiming the original text is unchanged. Existing
GPT checkpoints without this evidence remain usable in their existing screens,
but the strict comparison explains that a new verified reference run is needed.
Do not manufacture historical evidence by hashing today's files. This is a narrow
provenance addition to the existing GPT lifecycle, not a change to its algorithm.
The page links to creating a compatible reference GPT with the same inputs.

The baseline's own held-back score is available without a GPT. Its target-range
and digest policy is identical to the later paired comparison, so the first lesson
does not require a neural training run. Cancelling evaluation does not alter either
saved model. Reading the page never initiates training or evaluation.

Show three clearly labelled scores on those same targets:

1. N-gram using its one/two-token history.
2. GPT with that same history length: an equal-context prediction comparison.
3. GPT with up to its saved context window: a separate longer-context comparison.

The third score reveals the benefit or failure of longer context without implying
that the first two measured it. Batch CPU work within a documented budget, expose
progress/cancellation, and keep target identities the same in all three. Report
mean negative log probability in nats per target, target count, context policy,
fingerprints and per-target examples. Explain lower loss and perplexity without
claiming that either establishes useful answers or factual accuracy. These scores
are separate from GPT's existing randomly sampled training/validation history.

## Teaching, reproduction and verification

Use diagrams for fitting versus inference, count-to-probability arithmetic, unseen
histories, sampling and fair comparison. Every chart is computed from the selected
saved model or explicitly labelled worked arithmetic. Offer exercises changing
order, smoothing and sampling one at a time, and testing text absent from training.
Explain when counting baselines are useful, their sparse-history limitations,
memory growth and why neural models can share learned information across contexts.

Provide source excerpts and a runnable outside-app example covering fit, seen and
unseen histories, save/reload, seeded generation and held-back scoring. Include an
exact saved-artefact path for reproducing the app's numbers. Add glossary terms and
link the existing real-world manual to the verified page. British spelling, both
themes, keyboard operation, loading/empty/error states and no page overflow at
390 px apply throughout.

Tests independently hand-count tiny sequences, verify normalisation and no
validation leakage, bridge read/shard boundaries, check fit cancellation and
atomic publication, reload exact results and reject corrupt/provenance-mismatched
records. Compare real tiny GPT and count models on identical target IDs against
independent arithmetic, including the two GPT context policies. Exercise export,
deletion, reset, privacy and a real offline browser journey. Full repository gates
and independent review precede closure. This slice does not close the wider
regression/trees/clustering project.
