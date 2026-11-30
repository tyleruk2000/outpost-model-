# Task 27 — checkpoint export experiment

**Outcome.** Neither tokeniser met the prompt-to-prediction acceptance test.
The repository ships the repeatable experiment and an outside-the-app PyTorch
guide. It exposes no GGUF export endpoint, download, task, Modelfile or checkpoint
button. Existing training, checkpoints and tokenisers use their original code.
The experiment reached its per-type time box. Other approaches and future runtime
versions remain untested. Ollama itself was not run.

## What was compared

Two GPTs were trained using the ordinary app routes, in a temporary lab, on the
CPU. Both had two blocks, two heads, width 64, learned position tables with 32
positions, dropout zero and tied output weights. All break-it switches were off.
Seed 0, random batches of 8 windows, 12 AdamW steps, learning rate 0.003, two
warm-up steps, weight decay 0.1 and gradient clipping 1.0. The experiment opens
the saved step 12 with its own tokeniser. The short, repeated training text and
the fixed prompts are checked into the test. Their purpose is to exercise
known character, byte and merge boundaries. Quality of generated prose was not
evaluated.

* Character vocabulary: 26 entries including unknown ID 0.
* Byte-pair vocabulary: all 256 byte IDs plus 45 actual learned merges. A
  ceiling of 320 was requested. The tokeniser stopped at 301 entries when no
  eligible pair remained.
* Run training-text SHA-256: `58a3f4378b5f6035b6e3508bd16fe7e6f629d1ee3b52bf4452d3b7f900da8794`.
  Validation-text SHA-256: `16497130c6bc6c0e79b7f96e7a2a5e556259f9f0639975c207716b543547739e`.
* Inputs include leading and trailing space, adjacent spaces, a tab, blank
  lines, a non-breaking space, punctuation, a contraction, digits, accented
  text, a combining mark and consecutive unseen emoji. Neither implementation
  inserts a beginning-of-sequence token. The runtime tokenises each complete
  UTF-8 prompt itself. It has no custom tokeniser callbacks or lab-side
  pre-splitting. It clears the model context before each new input.
* GGUF weights are unquantised float32. The exporter maps the lab's existing
  embedding, learned position, layer normalisation, QKV, attention output and
  MLP matrices and biases to the runtime's GPT-2 tensor names. GPT-2 uses the
  token table for the tied output in the absence of a separate output tensor.
* macOS 15.6.1, arm64, Python 3.13.5, PyTorch 2.15.0, NumPy 2.5.5, gguf
  0.19.0, llama-cpp-python 0.3.38. The distributed llama.cpp revision was
  `f5e6915c28f10330885fcb9243a93ae98d3115ab`. Python applied float64
  softmax to each implementation's complete final-position logits.
  [Bundled runtime vocabulary implementation](https://github.com/ggml-org/llama.cpp/blob/f5e6915c28f10330885fcb9243a93ae98d3115ab/src/llama-vocab.cpp).

Each prompt must have the exact same input IDs and ordered top five predicted
IDs. Every next-token probability must be within 0.01 absolute difference.
The following counts are independent. A near probability on a different input
does not make its tokens match.

| Tokeniser and attempt | Input IDs / 20 | Ordered top five / 20 | All probabilities within 0.01 / 20 | Largest absolute probability difference |
| --- | ---: | ---: | ---: | ---: |
| Character, initial, RWKV byte trie | 16 | 16 | 16 | 0.02051787476828755 |
| Character, fix 1, unigram | 19 | 19 | 19 | 0.01563253672670592 |
| Character, fix 2, Soprano | 12 | 14 | 15 | 0.1679708561611289 |
| BPE, initial, GPT-2 pre-tokeniser | 15 | 15 | 17 | 0.04048334878410077 |
| BPE, fix 1, `poro` metadata | — | — | — | Runtime refused the file |
| BPE, fix 2, documented `poro-chat` metadata | 19 | 19 | 19 | 0.023244105094027783 |

**Identical-ID control.** For each prompt, we also passed the original lab IDs
directly to llama.cpp. All five loadable candidates matched the original
checkpoint's ordered top five on all 20 prompts. The largest probability
difference across these control predictions was 0.000007640729557722992 for
character weights and 0.0000018805635864926895 for BPE weights. These controls
test the converted weights in isolation; the table above tests the entire text
path.

The manifest contains 100 rows, one per prompt for each of the five loadable
candidates. Each row holds the text, both input sequences, both ordered top
fives, the largest absolute difference over the whole vocabulary, the ID and
both probabilities producing that difference, and the identical-ID control.
There are zero prediction rows for the rejected metadata spelling.
[Per-prompt comparison manifest](task-27-comparisons.jsonl).

## The two fix attempts per type

1. Character initial candidate encoded each known character as its complete
   UTF-8 byte sequence in the RWKV trie. Unseen characters fell back once per
   byte. The lab gave 🦔 ID `[0]` and the runtime gave `[0, 0, 0, 0]`.
2. Character fix 1 moved to the runtime's code-point unigram unknown fallback
   with whitespace preservation. It handled a single unseen emoji but fused
   two adjacent unseen ones. For 🦔🦊, lab `[0, 0]`, runtime `[0]`. Ordered
   top five changed from `[2, 15, 19, 14, 24]` to `[2, 15, 14, 19, 20]`.
3. Character fix 2 used Soprano's per-code-point unknown fallback and a
   merge table with no applicable pair. It kept both unknown IDs but normalised
   case and whitespace. A newline went from `[1]` to the space ID `[2]`.
   The largest probability difference on that prompt was 0.1679708561611289.
4. BPE initial candidate preserved byte IDs and all learned pairs in merge-rank
   order, using GPT-2 chunking. The lab recognised `" red-blue"` as `[287]`,
   while llama.cpp split it into `[260, 45, 261]`.
5. BPE fix 1 selected Poro's broader grouping to keep hyphens together but
   used the wrong metadata spelling, `poro`. The released runtime reported
   `error loading model vocabulary: unknown pre-tokenizer type: 'poro'`.
   This consumed the first fix attempt. No probabilities were obtained.
6. BPE fix 2 used the runtime's accepted spelling, `poro-chat`. It retained
   the hyphen and contraction merges but split the full stop from `" seal."`.
   Lab `[299]`, runtime `[293, 46]`. The ordered next IDs went from
   `[289, 291, 260, 299, 298]` to `[291, 260, 292, 298, 297]`.
   For next token 289 the lab assigned 0.029521338183485093 and the runtime
   assigned 0.006277233089457309.

## Verification

The acceptance test was written and run before the prototype writer.
From the repository root:

```sh
/private/tmp/modellab-task27-runtime/bin/python -m pytest server/tests/test_export.py -m slow -n0 -q --basetemp=/private/tmp/modellab-task27-red
```

Two red tests, both `ModuleNotFoundError: No module named 'gguf_experiment'`.
The real runtime acceptance checks then failed with the observed differences
above. None of the compatibility failures became a passing export.

The first Python package build overrode the requested Metal-off flag. The
loader reported zero layers on GPU, but context creation failed while
initialising Metal. The distributed source archive's SHA-256 was
`0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f`.
Setting the Apple wrapper's forced `GGML_METAL` value to OFF produced a CPU-only
build reporting NEON, ARM_FMA, FP16_VA, MATMUL_INT8, DOTPROD, ACCELERATE and
REPACK. No llama.cpp source was modified. The first harness read the last row
of a capacity-sized scores buffer. Inspection of the binding's `eval` method
showed that only the first `n_tokens` rows are valid. The corrected harness
indexes `n_tokens - 1` and all measurements here use that evaluated row.
These were setup and measurement corrections before switching tokenisers.

```sh
MODELLAB_THREADS=1 OMP_NUM_THREADS=1 /private/tmp/modellab-task27-runtime/bin/python -m pytest server/tests/test_export.py -m slow -n0 -q --basetemp=/private/tmp/modellab-task27-verified
```

Five fixed-input numerical checks passed and five prompt-parity checks had
expected failures in 2.99 seconds. Only the explicit per-prompt mismatch
exception is marked as expected. Failure to install/load the runtime, execute the
model or meet the separate fixed-input criteria is not an expected mismatch.
Absent optional packages skip the experiment. `--runxfail` exposes the five
failed export gates directly. The runtime pads the 32-position context's
allocation to 256 and prints a warning; every evaluated sequence was within
the checkpoint's 32 learned positions.

The full Python example in the guide was executed with the saved BPE run.
It printed `[115, 280, 46]` for `"seal."` and `[299]` for `" seal."`.
The leading token for the second prompt was 289, text `" can't"`, at 2.95%.
The guide includes commands for creating an isolated test environment on a
new machine. The experiment used its own temporary environment with read-only
access to existing Python 3.13 lab libraries; the app environment was unchanged.
[Outside-the-app guide and build commands](../../../../docs/export-for-ollama.md).

## Files and scope

* `server/tests/test_export.py` — offline checkpoint training, independent
  inference and acceptance tests.
* `server/tests/gguf_experiment.py` — isolated, test-only candidate writer.
* `server/tests/requirements-gguf.txt` — optional test tools.
* `docs/export-for-ollama.md`, `docs/glossary.md`, `README.md` and
  `THIRD-PARTY.md` — hands-on guide, terminology, discovery and licences.
* This report and `task-27-comparisons.jsonl` — results and per-prompt evidence.

No application dependency, trained model, live data, task lifecycle or storage
setting changed. Direct execution with Ollama, larger models, and models made
with a break-it switch were outside the verified scope. The controller owns
independent review, full gates and commits.

## Independent review follow-up

The review found no release blocker and requested two guide corrections.
The explanation now says that more data can change learned merges and cannot
guarantee matching IDs. The setup block uses a fail-fast subshell and imports
both verification packages before pytest. It prints the temporary working
folder so readers can still locate the comparison files.

A shell probe executed the guide's actual block with disposable stand-ins
for the installation commands. Before the change a build error continued to
pytest and the block exited 0. After the change, a forced build failure exited
23 and a forced import failure exited 47. Neither reached pytest.
`server/.venv/bin/python -m pytest server/tests/test_docs.py -n0 -q`
passed 21 tests in 0.25 seconds. The model experiments and their results are
unchanged.

## Controller verification and review

Independent review approved the numerical experiment and independently
recomputed all five candidates' counts and errors from the 100 saved rows.
The two minor guide findings were corrected and checked by the controller.
Final default server gate: **1,740 passed, four skipped in 126.74 s**. Web:
**863 passed**, typecheck and production build passed. The optional runtime
checks reported **five passed, five narrowly expected parity failures**; these
are evidence against shipping export, not successful end-to-end exports. The
final guide edits passed all 21 documentation checks. No application or browser
source changed; the twelve passing Task 35 browser journeys remain applicable.
