# Task 28 Part C — standard-tools example and reader guides

## Standalone runtime ready for independent review

The optional example is in `examples/standard_tools`. It uses its own Python 3.13
environment, exact direct pins and a uv lock. It changes no lab server dependency.
Apple Silicon macOS and Linux x86-64/AArch64 are the environment targets, with the
CPU PyTorch index for Linux. Execution was checked on Apple Silicon macOS 15.6.1
using CPU, not on Linux or accelerators. Exact installed versions in the run
were Python 3.13.5, PyTorch 2.15.0, Tokenizers 0.22.2, Transformers 4.57.6,
PEFT 0.18.1, Accelerate 1.16.0 and safetensors 0.8.0. Test runner pytest 9.2.0.
The lock resolves 34 packages across the platform targets.

**Data and loss.** `train.py` and `adapt.py` read local UTF-8 text or Markdown files
recursively, normalise newlines and trim outside whitespace, skip empty text and
keep one representative for each exact SHA-256 content match. Seed 42 shuffles
sorted unique documents, reserving one document or the floor of a fifth,
whichever is larger. The scratch byte-level BPE sees only the training documents.
Windows are formed within each document. Each starts one token before the previous
window’s end, so every valid next-token target counts once, including each end
marker. For a batch the script pads on the right, masks padded label IDs to -100
and lets the Transformers GPT-2 loss shift the labels internally. Validation sums
the mean for each batch times its valid shifted target count and divides by the
total target count. Evaluation is in eval mode without gradients. The same
held-out windows and tokeniser are used before and after the update loop.

**Saved input and output.** `train.py` writes a standard GPT-2 config, model
safetensors, generation config, the fast tokeniser files, `split.json` with
relative source paths and post-normalisation content hashes, and `metrics.json`
with configuration, versions and measured loss. `adapt.py` wraps only GPT-2’s
packed Q/K/V projections in PEFT LoRA, trains the LoRA matrices, digests actual
frozen and trainable parameter bytes before and after, and saves adapter
safetensors/config plus the original tokeniser and the split and metrics. It
checks that the original weights stayed byte-identical in memory and records
whether trainable bytes changed. The base files on disk are read-only. The
adapter metrics fingerprint base config, model weights and tokeniser rules.
`inspect_saved.py` checks this fingerprint before PEFT reload; a moved copy of
the exact base works. It prints prompt IDs and pieces, five raw probabilities
and logits, greedy generated IDs and decoded text, context size, budget and
the stop reason. It disables implicit generation defaults and excludes segment
IDs so prediction uses the same input convention as the optimiser. All scripts
set Hub offline mode and refuse non-directory model input. They request
safetensors and disable remote model code. The local pretrained input scope is
unquantised GPT-2 with a single `model.safetensors`, `config.json` and its exact
fast tokeniser. The test runs a miniature local GPT-2, rather than fetching a
pretrained one.

## Verification

- RED: `UV_CACHE_DIR=/private/tmp/modellab-task28-standard-uv uv run --locked --offline pytest -q`
  from the example directory produced four failures on missing `train.py` or
  `inspect_saved.py` before implementation. With the initial code it detected a
  candidate mismatch (saved model direct argmax 222, inspected argmax 262). The
  tokeniser was including all-zero segment IDs, which GPT-2 can embed and add
  to its inputs. Suppressing segment IDs matched the training forward pass.
- Extra regression RED: from a temporary script copy, remove
  `labels = ids.masked_fill(attention == 0, -100)` in favour of `labels = ids`.
  The multi-document test failed (actual 5.28563005 versus direct unpadded
  target mean 5.27111688). This check separately rebuilds all six unpadded
  windows from fixed corpus lengths, runs the saved model and sums direct
  cross-entropy over 135 targets. The two validation batches have different
  target counts and one document crosses a window boundary.
- GREEN: `UV_CACHE_DIR=/private/tmp/modellab-task28-standard-uv uv run --locked --offline pytest -q --basetemp=/private/tmp/modellab-task28-standard-final`
  from the example directory gave **5 passed in 25.71 s**. The fresh subprocesses
  run from an unrelated directory, with an empty Hub cache and a guard rejecting
  socket calls, DNS lookups and imports of `modellab`. They compare saved
  validation loss and real top probabilities with a separate model forward,
  check the held-out repeated byte never became a learned training merge,
  check vocabulary/IDs and actual changed odds after reloading PEFT, check the
  frozen digest and on-disk base bytes, reject an intentionally changed base
  config, and verify actionable errors for a Hub-style path, duplicate-only
  corpus and existing output.
- `uv lock --check --offline` with that cache resolved the unchanged 34-package
  lock in 2 ms. The full lab suites belong to the controller.
- Fresh-process reinspection after disabling model generation default overrides
  had byte-identical JSON against both saved scratch and LoRA inspection
  records. The spurious BOS-default warning no longer appeared.

## Documented demo evidence

The scripts were run as below with the locked isolated environment. It was
initially installed and locked with `uv sync --python /opt/homebrew/bin/python3.13`,
which explicitly reached the package registry. The five runtime processes used
`uv run --locked --offline`, local data and local model files, with no model or
dataset download. The temporary workspace for the stored evidence is
`/private/tmp/model-lab-standard-run.i93ncb` on this machine.

```bash
workspace=$(mktemp -d /private/tmp/model-lab-standard-run.XXXXXX)
mkdir "$workspace/texts" "$workspace/adapt-texts"
printf '%s\n' 'Rain fills the barrel. Close the lid.' > "$workspace/texts/a.txt"
printf '%s\n' 'The barrel holds water. Open the tap.' > "$workspace/texts/b.md"
printf '%s\n' 'Rain on the roof fills the water barrel.' > "$workspace/texts/c.txt"
printf '%s\n' 'Use the water on the garden in the morning.' > "$workspace/texts/d.md"
printf '%s\n' 'The shed has a blue door. Oil the hinges.' > "$workspace/adapt-texts/a.txt"
printf '%s\n' 'The blue gate swings into the garden.' > "$workspace/adapt-texts/b.md"
printf '%s\n' 'Close the blue gate before you water the plants.' > "$workspace/adapt-texts/c.txt"
uv run --locked --offline python train.py --texts "$workspace/texts" --output "$workspace/model" --steps 24
uv run --locked --offline python inspect_saved.py --model "$workspace/model" --prompt 'Rain fills the'
uv run --locked --offline python adapt.py --model "$workspace/model" --texts "$workspace/adapt-texts" --output "$workspace/adapter" --steps 12
uv run --locked --offline python inspect_saved.py --model "$workspace/model" --prompt 'The blue'
uv run --locked --offline python inspect_saved.py --model "$workspace/model" --adapter "$workspace/adapter" --prompt 'The blue'
```

| Observation | Scratch GPT-2 | LoRA on the saved GPT-2 |
| --- | --- | --- |
| Train / validation documents | 3 / 1 (`c.txt` held out) | 2 / 1 (`b.md` held out) |
| Measured valid validation targets | 22 | 28 |
| Context, width, blocks, heads | 64, 32, 2, 4 | Unchanged |
| Vocabulary | 275 | 275 |
| Batch and steps | 4 windows, 24 updates | 4 windows, 12 updates |
| AdamW learning rate | 0.003 | 0.005 |
| Parameters eligible for updates | 36,320 | 1,024 of 37,344 |
| Validation loss before | 5.562915325164795 | 4.559842586517334 |
| Validation loss after | 3.176788091659546 | 4.183429718017578 |
| Last sampled training batch loss before its update | 2.9771764278411865 | 3.7761666774749756 |
| Base weights / LoRA tensor-byte checks | All base parameters eligible | Frozen unchanged, trainables changed |

The scratch prompt `Rain fills the` encoded to `[51, 66, 262, 222, 71, 74, 77, 77,
84, 260]`. Top predicted ID 260 (piece `Ġthe`) had probability 0.0638565123.
Greedy generation returned `[260, 222, 222, 222, 222, 222, 222, 222]`, which
spelled `" the       "` and stopped at the eight-token budget. For `The blue`,
base and adapted prompt IDs matched `[53, 258, 222, 67, 77, 86, 70]`, with the
same top piece `d` at ID 69. Its probability moved from 0.0095174136 to
0.0512829535. In this case both generated `[69, 84, 260, 260, 222, 222, 222,
222]` (`"ds the the    "`), stopping at the budget. These are real files and
real next-token scores from short CPU smoke training. The held-out documents
come from related miniature corpora and are different in the two stages.
These records establish neither useful prose quality nor downstream accuracy.

## Notices and glossary integration

Add an optional separate example environment section to `THIRD-PARTY.md`,
citing `examples/standard_tools/uv.lock`. Direct dependencies: PyTorch 2.15.0
(same expression already documented for server), Hugging Face Tokenizers
0.22.2 (Apache-2.0 upstream, package Apache licence classifier), Transformers
4.57.6 (Apache-2.0 installed licence file), PEFT 0.18.1 (Apache-2.0 installed
licence file), and pytest 9.2.0 (MIT, test-only). Optional mention locked
transitives Accelerate 1.16.0 and safetensors 0.8.0 (both Apache-2.0 installed
licence files). No model, external corpus or package code is distributed with
the example.

Terms to add or reconcile with the reader material: activation function;
ablation and direct attribution; bandwidth, latency, unified memory, data
parallelism, sharding, tensor parallelism, pipeline parallelism; base model,
held-out documents, frozen weights, LoRA, EOS/end token, greedy generation,
safetensors, instruction tuning and task evaluation. If there is a ReLU entry,
remove the obsolete claim that the learning path uses a toy ReLU neuron.
Keep GPT's actual GELU formula and the hardware guide’s measured scope.
Primary references for the upcoming standard-tools guide include the
[Tokenizers quick tour](https://huggingface.co/docs/tokenizers/en/quicktour),
[Transformers GPT-2 documentation for the 4.57 series](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/gpt2),
[Transformers v4.57.6 source](https://github.com/huggingface/transformers/tree/v4.57.6),
[PyTorch optimiser tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html),
[PEFT v0.18.1 source](https://github.com/huggingface/peft/tree/v0.18.1), and
[Sentence Transformers evaluator](https://www.sbert.net/docs/package_reference/sentence_transformer/evaluation.html).

Six linked concept guides are drafted with the actual code’s names and
conceptual Mermaid charts. The standalone README, standard tools, storage and
chat reader guides and the existing reader-doc updates are pending the
controller's independent runtime review. No commits and no full lab gates
were run in this delegated part.

## Runtime review corrections (.28.20–.24)

- .28.20: Base reload requests Transformers' loading diagnostics and fails if a
  required tensor is missing or is reported as mismatched. The pinned loader
  already recognises the single saved tensor that backs both GPT-2 weight-tied
  tables. Inspection wraps with the saved PEFT LoRA configuration and uses
  `load_adapter` to check adapter-specific missing and unexpected keys directly,
  before returning any probabilities. The real subprocess tests remove an
  attention weight, remove the only tensor backing the tied tables, and remove
  a saved LoRA B matrix. An intact weight-tied base and adapter still load.
- .28.21: When the base has a readable standard split record, adaptation
  checks the chosen validation documents' normalised text hashes against
  recorded base training hashes. A known overlap refuses the run and names the
  offending validation file. Fit reports
  `adapter_updates_and_recorded_base_training_no_exact_overlap` when the check
  runs cleanly. Without a usable record it reports
  `adapter_updates_only_base_training_unknown`. This describes exact text in
  the recorded corpus. It makes no claim about near-duplicates or a separate
  task test.
- .28.22: Scratch saves the original tokeniser fingerprint in GPT-2 config
  and metrics. Reload recomputes it from the fast encoding rules and special
  IDs. A same-size vocabulary with swapped IDs fails. Other compatible local
  GPT-2 folders remain usable when the supplied tokeniser is their original one.
- .28.23: Both writers save into a private temporary sibling and publish the
  completed directory with the operating system's exclusive rename
  (`renameatx_np` on macOS, `renameat2` on Linux). Failures clean the stage,
  preserving the final path for retry. A last-minute writer that claims the
  selected path wins and keeps its directory, including an empty one. The
  tests inject a write failure into the real tokenizer save operation in each
  CLI, retry the same command, and separately create an empty destination
  during a real staged save. A filesystem that cannot perform the exclusive
  move produces a message to choose another output filesystem. Linux runtime
  remains unverified.
- .28.24: `--learning-rate` accepts a positive finite number in both training
  scripts. Defaults are unchanged (0.003 for scratch, 0.005 for adaptation).
  A non-finite loss during or after training suggests the actual option.
  Initial validation failure instead points to the input weights and tokeniser.
  The regression deliberately sets a rate that makes a tiny real run non-finite.

RED was the locked offline test group selected with
`-k 'missing_base_tensors or missing_adapter_tensor or recorded_base_overlap or swapped_token_id or failed_save or late_output_collision or nonfinite_loss'`
at `--basetemp=/private/tmp/modellab-task28-standard-review-red`. It produced
8 failures, 5 deselections in 34.73 s. The unsafe model and adapter loads returned
success. The old adaptation accepted the overlap, token IDs swapped silently,
both writes left a partial folder after the injected failure, the late folder
wasn't preserved as empty, and the learning-rate flag was unavailable.

The five demo processes were rerun after the corrections at
`/private/tmp/model-lab-standard-rereview.eUfDJF`. The three inspection JSON
outputs compared byte for byte with the earlier results. Scratch and LoRA
validation losses and valid target counts match the measured table exactly.
The new LoRA scope reports no exact overlap with recorded base training. Its
weights check still reports unchanged frozen weights and changed trainable
weights. `uv lock --check --offline` resolved the unchanged 34-package lock in
2 ms. No dependency versions changed.

GREEN. From `examples/standard_tools`,
`UV_CACHE_DIR=/private/tmp/modellab-task28-standard-uv uv run --locked --offline pytest -q --basetemp=/private/tmp/modellab-task28-standard-review-green`
gave **13 passed in 68.92 s**. The full optional-project suite reran the original
standalone workflow, direct probability and weighted-loss checks, and the eight
new review regressions. No commits or full lab gates were run in this fix pass.

## Part C reader deliverables

The verified standalone run is now a beginner-facing walk-through in
`docs/standard-tools.md`. It gives the exact local document creation, separate
uv installation, scratch training, fresh-process inspection and LoRA commands,
explains how shifted labels and padding determine the saved loss, and records
the measured outputs and their limits. It distinguishes a compatible local
pretrained GPT-2, the same tokeniser and base revision, from a different
architecture or deployment format. The task-evaluation table distinguishes
scratch training, tuning, embeddings, retrieval and generation. The example
directory’s README gives the command contract and links to the walk-through.
No runtime files or pins changed after the approved fix round.

The six new concept guides are indexed under `docs/concepts`. Each includes
a plain explanation, diagram, code shapes, real screen actions, source
links and common misunderstandings. The Surprise guide and Neurons guide
were updated after checking the Explore completion files on disk. Surprise
now describes the bounded validation opening and missing-dataset prompt
fallback. Neurons describes the cooperative stop and the layer’s actual
firing-rate list. Architecture includes the confirmed dataset sample,
neuron stop and neuron layer routes.

`docs/storage-and-timing.md` explains local catalogue, source placement,
tokens, weights, archive and reset boundaries, then distinguishes logical
batch bytes, filesystem benchmark readings and actual device time.
`docs/chat-and-generation.md` distinguishes text completion from learned
instruction following and the per-reply work budget from the rolling
context. It records newline, budget, manual stopping and failure as visible
states, notes that later turns can reread the last token if retained, and
links to Settings and API access. The Docker diagram shows host, container,
persistent volume and the optional host-source folder. Its setup, backup
and verification instructions retain their existing tested commands and
platform scope.

The project README now has the three ways to run, direct Mac setup, first
run and Outpost examples, all thirteen screens, controlled experiments,
standalone workflow, Settings API and the later programme’s actual status.
Walkthrough covers the current saved-step, attribution, neuron and
Surprise views and links to the exact guides. Architecture and model-kind
docs explain the queue, data stores, adapter abilities, API and examples.
Contributing, Build your own and the experiments guide link the learner
routes without changing their existing test or experiment conditions.
Existing screenshot references were retained. Updated in-app screenshots
are Part D work.

The controller's glossary was checked against these pages and is in the
reader-review scope. It covers the new terms, GPT GELU and the two uses of
adapter. The optional-project package notice requests are above. The
Guides owner coordinated the new document and source paths.

### Focused reader verification

- `.venv/bin/python -m pytest -q -n 0 tests/test_docs.py --basetemp=/private/tmp/modellab-task28-reader-docs-release`
  from the server directory gave 21 passed.
  The existing concept-check helper was also run over all six new guides
  and verified their See it/Read it sections and actual excerpt files.
  The initial link check found missing README heading anchors during the
  screen-map edit. The first-run, Outpost and screen headings were restored
  and all relative-link and anchor checks passed.
- `pnpm exec vitest run src/features/guides/Guides.test.tsx src/features/guides/GuideMarkdown.test.tsx`
  from web gave 15 tests passed in 2 files. All 11 new or updated Mermaid
  diagrams parsed using the installed renderer in strict mode in a DOM
  test environment, including the new Docker diagram.
- `git diff --check` passed. Full project gates and browser journeys are the
  controller’s integration work. No build or deployment, external contact
  to Outpost, GPU run or fresh screenshots were performed in this part.

### Reader review fix round 1 (.28.36–.39)

- The standalone guide describes the recorded greedy continuation as the top
  piece followed by seven space tokens. Three documents supplied updates.
  The fourth supplied the separately reported held-out loss.
- The API glossary distinguishes SSH forwarding to the lab’s loopback
  listener, with SSH authentication, from direct non-loopback access in
  network mode with a Bearer token.
- Architecture and the model-kind guide say that One step can read a full
  checkpoint from a connected named weights location. An archived run needs
  restoration first. Confirmed against `RunStore.require_local`
  and `RunStore.open_step`.
- Architecture states that character tokenisers train within the request for a
  training split up to 50 million characters and in a background thread for
  larger splits, following `CHAR_IN_REQUEST_CHARS` in the tokeniser store.

`.venv/bin/python -m pytest -q -n 0 tests/test_docs.py --basetemp=/private/tmp/modellab-task28-reader-review-final`
from the server folder gave **21 passed in 0.24 s**. Focused Guides tests gave
**18 passed in 2 files**. `git diff --check` passed. No runtime changes or full
gates in this scope.
