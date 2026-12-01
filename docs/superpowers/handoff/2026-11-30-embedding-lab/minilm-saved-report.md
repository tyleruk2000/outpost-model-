# MiniLM A3 numerical checkpoints, evaluation and inference export

Implemented in eight paths under `examples/embeddings/minilm`. This work is uncommitted, ready for independent review against A2 `f2cf4a3`. The approved support module `archive.py` handles fixed bounded file reads and exclusive publication. `saved.py` owns the checkpoint/export schema and verification, `evaluate.py` the measurements. Changes to `reader.py` reuse verified-byte BERT construction and expose the weight source. `minilm.py`, its README, and two test modules complete the command-line workflow.

## Verification

Local durable review package: `/private/tmp/modellab-minilm-a3-final/owned.diff`, 82,049 bytes, SHA-256 `c81bad722c1f726f4d9cbe344b5dbe85993db05e16b5c739ff9381248dd47657`. Eight exact file hashes are in `owned.sha256` there. The patch reverse-applied in check mode with strict whitespace validation. The complete command vectors, working directory, selected cache, denied paths, process timing and peak sampled output-tree size for each actual arm are in the same directory's `*.command.json` and `*.time`. Its eight `*.jsonl` files contain the actual CLI receipts. `verification.json` records output sizes and SHA-256 values, paired counts, resource measurements, complete step identity and next-update evidence. `all-tensor-digests.json` records each of 422 independently compared entries. `evidence.sha256` covers the review package and acceptance evidence.

From `examples/embeddings/minilm`, with repo=/Users/tylerallen/Documents/projects/outpost-model-, python=/private/tmp/modellab-minilm-reader-env/bin/python:

```sh
env PYTHONPATH="$repo/server" "$python" -m pytest -q tests/test_adaptation_saved.py tests/test_adaptation_acceptance.py
env PYTHONPATH="$repo/server" "$python" -m pytest -q tests/test_adaptation_acceptance.py -k cli
env PYTHONPATH="$repo/server" "$python" -m pytest -q tests/test_adaptation_saved.py -k replaced_publication
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb /bin/sh /private/tmp/modellab-minilm-a3-acceptance/optional.sh
```

RED: first focused run, 4 failures and 11 fixture errors for missing modules; CLI help test failed because adapt did not exist. Two fault-injection tests reproduced an acknowledged replaced destination parent and same-inode changed bytes. Final optional gate including pinned reader, both JS exceptions, A1/A2 and authored cross-epoch subprocess regression: **128 passed in 29.32 s**, Python 3.13, locked Python project, network denied, cache empty. The shell script records exact optional environment variables, fixture paths, and `uv run --locked --offline --no-sync pytest -q`. Logs in `/private/tmp/modellab-minilm-a3-acceptance/{red,cli-red,publication-red,optional}.log`.

Core gate, from `server`:

```sh
env PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server \
  UV_CACHE_DIR=/private/tmp/modellab-minilm-reader-uv uv run --locked --offline --no-sync pytest \
  tests/test_minilm_inputs.py tests/test_embedding_math.py tests/test_embedding_model.py \
  tests/test_embedding_training.py tests/test_embedding_corpus.py
```

**127 passed in 10.14 s**. The initial command without explicit trusted source imported the stale installed Model lab package in xdist workers (missing embeddings package, 404s, two collection errors, 101 failures). The corrected source-tagged command is above. Both logs are retained as `core.log` and `core-source.log` in the acceptance directory. No core or dependency changes. Parent owns the full repository gates.

## Archive and CLI

The single safetensors archive stores exactly 103 named FP32 weights, the original consecutive position buffer, two independent CPU RNG states, canonical bounded input/record bytes, all ten pinned small assets, and (after one update) 101 FP32 triples of scalar step + AdamW moments. Validation checks bounded file, header, names, shapes, layout/offsets, typed record/identity, supplied digest, original asset pins, step-zero raw tensor map and disconnected pooler pins, finite weights/moments, positive second moments or zero, deterministic replay of sampler/seen passages and last batch, and independently retokenised exact manifest. The full original record is checked against runtime for exact continuation. Opening for inference validates training evidence without building AdamW. Checkpoint identity and optional expected digest are distinct. A standalone file supplied without independent evidence establishes local consistency. Evaluation is measured before every publication and verified against frozen IDs, grades, rank bounds, actual encoding counts and the aggregate. The standalone checkpoint SHA-256, separately retained by the caller, binds the stored observations to the exact file.

The CLI accepts adapt/resume/evaluate/inspect-checkpoint/export/inspect-tuned. Scheduled files, evaluation reports and update traces have exclusive names. Tuned SHA-256 verification addresses the exact lineage file, whose payload hashes cover all eleven inference payloads. The export receipt records both lineage ID and lineage-file SHA-256. Explicit comparison uses `evaluate ... --compare-base BASE` to produce base and selected rankings plus paired wins/ties/losses in one report. No raw source text enters training command stdout. For a private projection, tuned export requires explicit confirmation. Full checkpoints contain their original source evidence and require a private store. Terminal publication verifies bytes and destination identity after rename. A failed tuned directory publication can leave a private staging directory, deliberately preserved when ownership is uncertain.

## Actual controlled measurements

The predeclaration is `/private/tmp/modellab-minilm-a3-acceptance/plan.txt`, copied to the final evidence. Actual pinned weights SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. Core-owned authored and Outpost teaching projections came from `/private/tmp/modellab-minilm-input-correction1.WsBy9U`. Pinned Outpost docs canonical bundle 138,445 bytes, `pair_3a53f65b2a1f1cd23c0e2db69e940765668bd22bea35a90b49b9710cad708659`. Both numerical arms used 9 retained training questions, six updates, checkpoint interval 6, batch two, learning rate 0.00002, temperature 0.2, dropout 0.1, seed 7, one CPU thread and run `012345abcdef`. The stop was after step five, when epoch zero had consumed all nine questions. Resume took the first batch of epoch one. The separately predeclared authored score is a cross-corpus evaluation of the same Outpost-trained encoder.

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb \
  /private/tmp/modellab-minilm-reader-env/bin/python /private/tmp/modellab-minilm-reader-net-probe.py
/private/tmp/modellab-minilm-reader-env/bin/python /private/tmp/modellab-minilm-a3-final/arms.py
/private/tmp/modellab-minilm-reader-env/bin/python /private/tmp/modellab-minilm-a3-final/verify.py \
  /private/tmp/modellab-minilm-a3-final
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-a3-final/inspect-tuned.sb \
  /private/tmp/modellab-minilm-reader-env/bin/python /private/tmp/modellab-minilm-a3-final/probe.py \
  /private/tmp/modellab-minilm-reader-assets/source/config.json \
  /private/tmp/modellab-minilm-input-correction1.WsBy9U/outpost/selection.json \
  /private/tmp/modellab-minilm-a3-final/recovered/step_6.safetensors
```

`arms.py` is an evidence harness that requires fresh output names. It wrapped each real CLI call in the recorded macOS denial profile and /usr/bin/time -l. Network probe returned EPERM. The resumed arm had no read access to the input projection folder, original base folder, previous two named reader imports or default Hugging Face cache. Tuned inference additionally had no read access to any of the three checkpoint directories. The explicit tuned profile probe for source, original base and recovered checkpoint returned errno 1 for all three. Each arm used an empty, separately checked HF cache. None imported FastAPI, Pydantic or pydantic_core. No live service, owner library, dependency installation or new acquisition was used.

Every named weight, legacy buffer, optimiser moment/counter, both RNG states, and embedded assets/frozen source bytes equalled the uninterrupted result bit for bit. The two complete records also matched after excluding elapsed time. Both raw step-six traces (scores, logits, masks and IDs included) were byte-for-byte identical: 12,306 bytes, SHA-256 `85d348779bfc60c633bd561f6f5498e86b2d90f5d6d7a1da5fd6e90598678962`. Next questions: weak-household-papers-27 and weak-household-papers-118. Six passages, 786 tokens, loss 0.060740113258361816, pre-clip norm 1.7464956045150757. The tuned weights changed 22,565,166 elements in 101 tensors. The two disconnected pooler tensors stayed identical to the pin.

The recovered checkpoint is 272,426,891 bytes (259.8 MiB), SHA-256 `81000af98b361c0282674dbaac4e0049e8c3c6ab0d5a4f748866ebf107d28ad1`. The whole arm's elapsed-time-bearing record produces 272,426,890 bytes and SHA-256 `47b5b26d4522bdaed86c16b8452818114be2b2d896967a5a551ab09942fa90ca`. Both starting snapshots are exactly 91,862,595 bytes with digest `6f8d5f7c64cf054b6c6cb0d325ee1336001de51c25384aeeda2bfb2e7109ff94`. Stop step five is 272,426,578 bytes, SHA-256 `04ee359c27de48563ff82a3d43ffb94f8fe8ee0add1949732ad9195dd8970201`. These actual mature checkpoints fit the 320 MiB file bound. The output store grew to 364,289,485 bytes (step 0 plus final) with sibling staging renamed in place. The 20 ms polling measurement counts logical bytes under the selected output root, including private stages. Input archives on a different volume and filesystem allocation overhead are separate. Increment B's staging/final reservations still need measuring.

The tuned folder contains exactly 12 files, 91,580,708 bytes. ID `all-minilm-l6-v2-tuned-daa6af663c050cef385666c6017e2a8b447b5a037b0a903242be5cca7a338c44`. Lineage digest `6706de1b136aade3fc9288b89b8e6f241f0e00482e71d4c579b0dd745b2f927f`. Reopened tuned/checkpoint prompt vectors both have raw FP32 SHA-256 `089750d54289ef212f951eae1b65c1be301008e6b4d87f46edf3aa9bcd7c65b0`. The selected last-layer trace also agreed exactly. All ten original files, including the model card, matched byte-for-byte.

| Process | Wall s | User s | System s | Peak RSS bytes |
| --- | ---: | ---: | ---: | ---: |
| Original six updates plus evaluation/saves | 10.35 | 8.50 | 1.67 | 2,201,321,472 |
| Five updates plus stop publication | 9.24 | 7.84 | 1.57 | 2,229,387,264 |
| Fresh-process resume, one update and save | 5.50 | 4.77 | 0.78 | 1,745,190,912 |
| Export, verification and receipt | 2.91 | 2.40 | 0.49 | 1,278,345,216 |
| Checkpoint inspection | 2.51 | 2.11 | 0.38 | 993,509,376 |
| Independent tuned inspection | 2.50 | 2.11 | 0.35 | 628,834,304 |
| Paired pinned-docs evaluation | 3.75 | 3.25 | 0.54 | 709,640,192 |
| Paired authored evaluation | 2.53 | 2.14 | 0.38 | 685,080,576 |

| Input and split | Questions / with answers | Judged / candidate pairs | Base → step 6 success@3 | Better / equal / worse first known rank |
| --- | ---: | ---: | ---: | ---: |
| Pinned docs train | 9 / 9 | 22 / 117 | 9/9 → 9/9 | 4 / 5 / 0 |
| Pinned docs validation | 22 / 22 | 29 / 704 | 21/22 → 21/22 | 2 / 18 / 2 |
| Authored train | 3 / 3 | 21 / 21 | 3/3 → 3/3 | 0 / 3 / 0 |
| Authored validation | 3 / 2 | 12 / 12 | 2/2 → 2/2 | 0 / 2 / 0 |

All measured corpus texts fitted a single stretch and produced zero unknown pieces, omitted UTF-16 units or invalid vectors. Validation inventories contained 32 distinct pinned-document passages and four authored passages. No final questions were scored. The paired reports retain individual scores/ranks and null grades, including both pinned-document regressions. In the separately generated arithmetic fixture, 255 copies of one known piece required two stretches and a literal unknown piece contributed a third passage stretch across the two passages. Two real FP32 scores, no judged pairs, zero denominator, null success rate. Evidence in `stretch.json`. JS tokeniser controls retain their earlier 20/22 agreements, Greek final-sigma and supplementary-CJK differences. The exported encoder is Python FP32. Worker ONNX/WASM and q8 remain separate work.

## Maximum-shape resource control

From `examples/embeddings/minilm`:

```sh
env HF_HOME=/private/tmp/modellab-minilm-a3-acceptance/empty-cache PYTHONPATH="$repo/server" \
  /usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb "$python" - \
  < /private/tmp/modellab-minilm-a3-acceptance/maximum_shape.py
env HF_HOME=/private/tmp/modellab-minilm-a3-acceptance/empty-cache PYTHONPATH="$repo/server" \
  /usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb "$python" - \
  < /private/tmp/modellab-minilm-a3-final/stretch_control.py
```

The separate resource control used actual pinned weights and generated token IDs/labels: 4 questions and 512 distinct passage rows, 254 content pieces per row plus two markers, 132,096 actual attended positions. One gradient-bearing update completed in 70.52 s at 1,973,551,104 bytes peak process RSS, trace 1,606,679 bytes, 22,565,376 gradient-bearing elements. Total process CPU time 79.26 s. It measures one full-shape update on this host and omits checkpoint/evaluation. Its generated labels do not measure retrieval quality. The pinned-document workload above is the actual retrieval evaluation. Outputs and harness in `/private/tmp/modellab-minilm-a3-acceptance/{maximum_shape.py,resource.log}`. The real-world workload, runtime/OS/hardware portability, queue/disk admission, RunStore/archive, integrated UI and deployment require later acceptance.

## Scope and recovery notes

The runtime is one Apple Silicon macOS CPU control with one Torch thread. Apply the memory/time measurements to that exact workload. Bitwise comparison excludes measured elapsed times. Standalone receipt provenance requires an independently retained identity/digest. The optional reader verifies the embedded canonical source bytes and resolved selection under A1 semantics. A later trusted core parent must rederive accepted selections from its PairBundle.

The first draft of the disposable measurement harness imported a local file named resource.py in place of the Python standard library; it stopped before starting an arm. The fixture script was renamed maximum_shape.py; the corrected harness was run twice, with the final evidence in a fresh root. A first nested macOS sandbox attempt was denied by the existing execution environment. The successful controls ran with the explicit outbound-denial profile via the approved execution path. No repository output depends on these disposable harness paths.

## Correction 1 after independent review

Both P2 findings from `/private/tmp/modellab-minilm-saved-review.md` are addressed in four existing owned paths: `archive.py`, `saved.py`, `evaluate.py` and `tests/test_adaptation_saved.py`. The original eight-file review package and its hashes remain in `/private/tmp/modellab-minilm-a3-final`. The corrected review package is `/private/tmp/modellab-minilm-a3-fix1`.

The checkpoint reader now validates the bounded record's field names, strict JSON types, bounds and mutually checkable evidence before reading the complete file. Checks cover the original receipt and tokeniser hash mapping, independently computable config/schedule hash, the exact named parameter groups and training recipe derived from the pinned architecture on Torch's meta device, deterministic sampler replay, last-update metrics, seen-passage IDs and the compact observation. The compact observation's query-level counts/ranks and inventories, encoding count bounds, coverage, success totals and rate must agree with its split totals and recipe. Subsequent payload checks still verify actual source and asset bytes, re-tokenise from the original files, check batch membership against the prepared input, verify weights/moments/RNG and match the measured coordinate and encoding counts. There is no archive version or wire-format change.

A failed exclusive publication now closes the held descriptor and leaves the private stage for inspection. It never uses a later pathname unlink for failure cleanup. A pre-existing destination is detected before creating a stage; the actual rename remains exclusive. A competitor that arrives after this check can still leave a private remnant. This avoids deleting a replacement and preserves an already published file. The existing README already documents possible private staging after failed publication.

The covering RED run on the original implementation had **15 failures** (14 independent malformed records permitted a 272 MB-sized read, and the injected replacement was removed after the cleanup's identity check). The records are sparse files with valid header names/shapes/offsets and deliberately invalid small records. A read guard rejects any attempted read over 2 MiB, and a separate guard forbids tensor decoding. Fields exercised include the four specific types reported in review plus a mismatched config digest, malformed base and tokeniser hashes, invalid metrics, seen IDs, and incorrect or out-of-range evaluation fields. The race test injects the competing file immediately before the attempted unlink, after the caller's final check. A separate collision test initially failed because the conservative cleanup left an unnecessary stage for an already occupied path. It now passes through the pre-existing-name check.

Exact local commands:

```sh
/bin/sh /private/tmp/modellab-minilm-a3-fix1/test.sh tests/test_adaptation_saved.py \
  -k 'precedes_full_file or check_unlink_window'
/bin/sh /private/tmp/modellab-minilm-a3-fix1/test.sh tests/test_adaptation_saved.py -k exclusive_output
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb \
  /bin/sh /private/tmp/modellab-minilm-a3-fix1/verify.sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb \
  /bin/sh /private/tmp/modellab-minilm-a3-fix1/test.sh
```

The first command produced 15 failed / 19 deselected in 5.16 s before implementation, and 15 passed / 19 deselected in 4.83 s afterwards. The collision RED gave 1 failed / 33 deselected in 0.63 s. The focused final gate in `verify.sh` ran both adaptation saved and acceptance modules under the existing OS network-denial profile: **39 passed in 27.88 s**. It included the separate-process authored epoch-crossing test. The previously saved recovered step six was restored with its original independent identity and SHA-256 `81000af98b361c0282674dbaac4e0049e8c3c6ab0d5a4f748866ebf107d28ad1`, size 272,426,891 bytes, epoch 1, 101 complete AdamW moment sets. Independent checkpoint inference produced the original prompt-vector digest `089750d54289ef212f951eae1b65c1be301008e6b4d87f46edf3aa9bcd7c65b0`. These checks use the original pinned local assets, locked environment, trusted server source and empty HF cache. The separate 512-passage resource experiment did not need repeating for these non-numerical changes.

Fresh correction-only patch `/private/tmp/modellab-minilm-a3-fix1/correction.diff`, 21,110 bytes, SHA-256 `b5c1eac3416cc7349731c5e3f0e967d097fe8f234286618136e4b7f650b2b1bf`. It forward-applies in strict check mode against the eight hash-verified original files and reverse-applies against the current sources. Full A3 patch against A2 `f2cf4a3` is `/private/tmp/modellab-minilm-a3-fix1/owned.diff`, 92,910 bytes, SHA-256 `69fabb2f1005792ae17feb7820307a20724fcc031926f12f74ada6695a21eebc`; it reverse-applies with strict whitespace checking. All eight final hashes in `owned.sha256` matched. RED, focused GREEN, reopen receipt, runner scripts and patch generation are in the correction directory. No commits, core changes or service changes. Independent scoped re-review remains with the parent.

The full locked optional suite then passed all **143 tests in 29.12 s**, including A1/A2, pinned reader and JS controls. The cache remained empty. Full result: `/private/tmp/modellab-minilm-a3-fix1/all-green.log`.
