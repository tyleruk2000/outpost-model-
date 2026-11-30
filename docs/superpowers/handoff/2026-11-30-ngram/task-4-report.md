# Task 4 report

An explicit evaluation measures the probability of each held-back target from its actual preceding IDs. A learner can score the saved N-gram on its own or select a verified causal GPT step. Both modes take targets 1 through 128, inclusive, or end at the last available ID if it occurs earlier. Index 0 supplies the first token of history. The target digest is SHA-256 of the ordered unsigned 32-bit little-endian target IDs, with no header.

## API for Task 5 and the example

`POST /api/ngram/models/{model_id}/evaluate` accepts `{"reference":null}` or `{"reference":{"run_id":"<12 hexadecimal digits>","step":2}}` and returns `{job_id}`. Use the existing status and cancellation endpoints. A job holds the N-gram service slot and model reservation until it finishes. Browsing metadata starts no work. A completed job carries its result in memory. It does not append scores to run metrics or saved models.

The result contains `first_index, last_index, target_count, target_id_sha256, input_evidence, model_id, reference, scores, examples`. The evidence is the full remeasured v1 record. The reference echoes the run and step or is null. Every score is `{history_rule,max_history,mean_nats_per_target}`. The history rule is readable text, and the maximum is a number of tokens. A standalone score has the key `ngram_short`. A comparison adds `gpt_short` and `gpt_native`. There are up to eight examples, each `{index,target_id,history_lengths,losses}`. The lengths and individual losses use the same keys as the scores.

The stages are `opening_model`, `checking`, `opening_train`, `opening_val`, `verifying`, optionally `opening_reference`, then `scoring`. Checking reports logical characters. Scoring reports completed target predictions, with a total of the target count times one or three policies. Other stages have a zero total. A cancellation exposes no partial score. Stop is checked between source pieces, shard reads of up to 64 KiB, ID hashing chunks, checkpoint decode and construction, and each model batch. Decode, construction and a single forward cannot be interrupted in their middle.

The Python API is `score_targets(model, validation_ids, *, gpt=None, progress=None, should_stop=None)`. It returns the arithmetic result on the supplied ordered sequence, without attaching source or model identity. `evaluate_saved(data_dir, model_id, reference, *, progress, should_stop)` reopens and verifies the model and its actual original inputs and supplies the identities. Progress takes `(stage,done,total)` for measured stages and `(stage)` otherwise. Both callbacks have defaults for a simple local caller.

## Reading and calculation

Evaluation reserves the original dataset and token location, checks and freezes its logical text under Task 3's 4 MiB allowance, compares the saved tokeniser digest and opens only the existing encoded files. The general fit encoder is allowed to re-encode a cache miss. The new read-only opener refuses missing files, a changed external directory, a missing placement receipt, inconsistent inventory or wrong ID count. It checks the manifest before reading IDs, caps it at 4 MiB and the placement receipt at 256 bytes, and reads by checked regular-file descriptors. External files must match their recorded versions. Each opened shard's version must stay stable through the read. Bounded immutable buffers back both fingerprinting and scoring. A test edits the validation file after hashing, reproduces the original score from the verified buffers and observes refusal on the next job. The evaluation never repairs or recreates a cache.

The final evidence pass checks current logical text again, reads both ID sequences, rechecks the catalogue tokeniser and compares the complete evidence record. Both readers stay open until the calculation finishes or unwinds. The saved-reference loader opens local, placed and archived steps, checks their byte size before decode and verifies the selected file's own run, step, causality, tokeniser and training evidence. An optional admission callback runs on the verified payload before allocating model parameters. The work and shape checks therefore apply to the exact configuration used to rebuild the weights.

The N-gram score takes the natural logarithm of its fitted probability with no sampling adjustments. GPT forwards use the existing batch method with its CPU comparison limits enabled. It groups equal-length windows and starts every supplied history at position zero. Both short policies use at most order minus one real tokens. The native policy uses up to the saved block size. GPT log-softmax takes the logits at the last real position in float64. Python's `math.fsum` aggregates individual losses before division by the target count.

## Evaluation limits and local measurements for the guide

This section supplies the measured material for Task 6's guide. The controller reserved publication of the complete guide for that task.

A saved step can occupy at most 256 MiB. The estimated upper bound on float32 parameter memory during GPT construction, including the separately constructed output projection, has the same limit. A batch has at most eight windows and at most two million logit elements and two million attention elements per layer. Admission conservatively charges each window at the longest length in its batch. The actual forwards group equal lengths. The two GPT policies together may use up to 16 billion matrix multiply-accumulates. For a window of length T, width C, depth L and vocabulary V the estimate is `T × (L × (12 or 4) × C² + C × V + 2 × L × C × T)`. The factor is 12 with the feed-forward network and 4 without. The estimate covers the dense projections and both attention products. It excludes operations such as softmax, element-wise arithmetic and memory copies.

The measurements used temporary local catalogues, a character tokeniser with 1,024 entries and an order-3 baseline with alpha 1. The fixture used the 1,023 consecutive code points beginning at U+0400, repeated eight times for training and twice for validation. Each reference trained for one real CPU update with batch size 2 and seed 0. A fresh process reopened each catalogue and posted a paired evaluation through HTTP. Each completed case scored 128 targets and returned digest `d1efcd59e8f19bf8a52438ab8d018a8c2c35c64703b33713a7fdfb323d5009dd`. The ordinary Tiny and Small architecture settings were used unchanged. Two Small-width variants bracket the chosen whole-comparison limit. Medium provides a larger refusal case.

The host used arm64 macOS, Python 3.15 and one CPU thread for the lab and numerical libraries. Each supervisor allowed 60 seconds wall time, 55 seconds soft CPU and 1.25 GiB process RSS, sampled every 10 ms. The reported RSS is the higher of the samples and the process's reported peak. It includes the app, PyTorch and the local test client in the same process. Job time runs from starting the request to observing terminal status. Scoring time is the arithmetic function within the job, after verification and model loading. The figures are single observations on this fixture.

| GPT (layers / heads / width / block) | Full step bytes | Estimated multiply-accumulates | Scoring / job seconds | Peak RSS bytes | Largest batch, windows / logits / attention elements |
| --- | ---: | ---: | --- | ---: | --- |
| Tiny (2 / 2 / 64 / 64) | 2,091,805 | 1,143,790,848 | 0.046 / 0.088 | 288,489,472 | 8 / 524,288 / 65,536 |
| Small (4 / 4 / 128 / 128) | 11,371,933 | 8,533,636,096 | 0.197 / 0.255 | 305,676,288 | 8 / 1,019,904 / 496,176 |
| Small-width variant (4 / 4 / 176 / 128) | 20,471,581 | 15,184,994,176 | 0.282 / 0.347 | 331,710,464 | 8 / 1,019,904 / 496,176 |
| Small-width variant (4 / 4 / 184 / 128) | 22,243,677 | 16,476,574,400 | refused / 0.049 | 300,367,872 | no forward |
| Medium (6 / 6 / 288 / 256) | 76,473,757 | 55,783,479,168 | refused / 0.057 | 348,864,512 | no forward |

Each admitted case made 32 bounded adapter calls across the two policies. The logit column sums T × V across windows and the attention column sums H × T² in one layer across those windows. With a budget refusal, choose a smaller verified reference or score the N-gram alone. A smaller saved snapshot from a compatible run can help with the file-size limit. Context and architecture determine the subsequent work decision. Reconnect original files for a placement refusal. A comparison with missing historical evidence requires a newly trained reference with the same dataset and tokeniser.

The local measurement harness and temporary catalogues are under `/private/tmp/ngram-evaluation-calibration-kLPPA3/`. The following was run from `server/` for presets `tiny, small, near, over, medium`. The prepare and scoring processes were separate.

```sh
export PYTHONPATH=.:tests MODELLAB_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python /private/tmp/ngram-evaluation-calibration-kLPPA3/measure.py "$preset" prepare
.venv/bin/python /private/tmp/ngram-evaluation-calibration-kLPPA3/measure.py "$preset" supervise
```

## Verification and paths

The initial focused run failed at the absent evaluation route with HTTP 404. The direct oracle then caught an incorrect assumption about the GPT adapter's existing per-window output. The implementation now uses the established list of full logit tensors, selecting the last row of each. A test expecting the wrong-directory failure from the comparison was corrected to the earlier shared RunStore refusal, `run_unreadable`. A separate red regression showed a cancellation issued during checkpoint decoding could still reach model construction. The verified preflight now checks Stop before construction.

From `server/`, `PYTHONPATH=. MODELLAB_THREADS=1 .venv/bin/pytest -n 0 tests/test_ngram_evaluation.py tests/test_ngram_service.py -q --tb=short` passed 58 tests in 12.01 seconds before the final boundary tests. The expanded suites cover ordered windows for every target, means from independent count arithmetic and unbatched saved GPT forwards, all eight examples, standalone equality, both tokeniser types, changed or missing sources and IDs, immutable scoring inputs, provenance and budget refusals before construction, placement, cancellation, read-only models and the existing Surprise path.

Changed paths are `server/modellab/datasets/encoded.py`, `server/modellab/kinds/gpt_kind.py`, `server/modellab/ngram/evaluation.py`, `server/modellab/ngram/routes.py`, `server/tests/test_ngram_evaluation.py` and this report. Repository gates and independent review belong to the controller.

The final focused command from `server/` was `PYTHONPATH=. MODELLAB_THREADS=1 .venv/bin/pytest -n 0 tests/test_ngram_evaluation.py tests/test_ngram_service.py tests/test_input_evidence.py tests/test_snapshots.py tests/test_surprise.py -q --tb=short`. It passed **162 tests in 32.39 seconds**. The preceding run before the decode-cancellation regression passed 161 in 36.61 seconds. All five calibration cases completed with their expected admission decisions. Ready for independent review.

## Independent review correction 1

All four findings in `task-4-review.md` have regression coverage.

1. The comparison calls `RunStore.get(..., measure=False, recover_placed=False)`. A placed run's availability check inspects its local inventory and original storage folder without completing interrupted work. A staging, publication or deletion record produces `placed_weights_pending`. The hint asks the learner to let an active save finish or open Runs with the original location connected for recovery. Strict step opening re-reads the current placement and checks the journal under the same lock used to begin a publication or deletion. It pins the selected file before releasing that lock, so an operation that starts after the catalogue lookup is also detected. Checkpoint decoding occurs outside the lock. The default run lookup, ordinary step opener and existing recovery paths retain their behaviour.
2. The strict GPT loader now compares the effective catalogue and payload architecture before rebuilding. Both records use the same model configuration function as reconstruction, including its defaults for older switches. The comparison covers shape, vocabulary, dropout, residual and normalisation switches, feed-forward and position settings, weight tying and causality. A contradiction identifies its field and refuses the score. The tests edit the catalogue's causal mask, attention head count and residual switch independently, leaving a real checkpoint intact. Each case requires an evidence mismatch before reconstruction.
3. Read-only external token opening now applies the existing external inventory check to the pinned destination. It verifies the complete set of numbered shard names as well as the versions and digests of the files it consumes. A real extra validation shard causes refusal and every external file survives unchanged.
4. An oversized token manifest or placement receipt now gives `ngram_evaluation_budget` with the filename and byte ceiling. For an oversized manifest the hint suggests a smaller dataset or fewer source files. For an oversized receipt it suggests another saved model or a fresh fit using local tokens. The regression uses otherwise valid JSON padded to exactly one byte above each limit and checks that evaluation does not rewrite it.

The new placed-weight cases create genuine pending inventory records in temporary local/external catalogues. They cover an interrupted deletion, publication and temporary staging, plus a deletion registered after the evaluation's first lookup. They verify the exact journal, baseline, checkpoint, temporary and published file state after comparison, then use the ordinary run route to check that it still recovers the intended operation. Original copies of the two additional shared paths are in `/private/tmp/modellab-ngram-evaluation-pre-fix1/server/modellab/training/`.

Round 1 changed `server/modellab/datasets/encoded.py`, `server/modellab/kinds/gpt_kind.py`, `server/modellab/ngram/evaluation.py`, `server/modellab/training/placed_weights.py`, `server/modellab/training/runs.py`, `server/tests/test_ngram_evaluation.py` and this report. The scoring arithmetic and the calibrated numeric limits are unchanged.

From `server/`, `PYTHONPATH=. MODELLAB_THREADS=1 .venv/bin/pytest -n 0 tests/test_ngram_evaluation.py -k 'pending_placed or disagreement or unexpected_external or metadata_limit' -q --tb=short` first failed all **10** cases in 2.41 seconds. Three journals changed during evaluation, a late pending deletion was overlooked, three contradictory architectures reached reconstruction, an extra shard was accepted and two oversized records were reported as changed files. After the fixes all **10 passed in 2.13 seconds**. The subsequent run including the evaluation, service, snapshot, data location, storage-run, run API, timeline, input evidence and encoded suites passed **266 tests in 51.79 seconds**.

The final verification on the frozen round-1 source was `PYTHONPATH=. MODELLAB_THREADS=1 .venv/bin/pytest -n 0 tests/test_ngram_evaluation.py tests/test_ngram_service.py tests/test_snapshots.py tests/test_data_locations.py tests/test_storage_runs.py tests/test_runs_api.py tests/test_timeline.py tests/test_input_evidence.py tests/test_encoded.py tests/test_locations.py tests/test_storage.py -q --tb=short -rs` from `server/`. All **304 tests passed in 54.12 seconds**. Ready for independent re-review.

## Dropout spelling follow-up

The strict GPT architecture comparison accepts an integer or floating-point number for the dropout rate on either side and compares their numeric values. A real paired evaluation now returns the same full result when the catalogue uses `0` and the saved checkpoint uses `0.0`. Dropout expressed as a Boolean, an actual rate change, a floating-point head count and a Boolean architecture switch expressed as an integer all still fail before reconstruction.

From `server/`, `PYTHONPATH=. MODELLAB_THREADS=1 .venv/bin/pytest -n 0 tests/test_ngram_evaluation.py -k 'dropout_spelling or catalogue_architecture' -q --tb=short` first failed the equivalent-spelling case with `input_evidence_mismatch` and passed the other seven cases in 2.52 seconds. After the change all eight passed in 2.70 seconds. This follow-up changes only `server/modellab/kinds/gpt_kind.py`, `server/tests/test_ngram_evaluation.py` and this report.

The complete evaluation and snapshot suites passed **98 tests in 32.65 seconds** with `PYTHONPATH=. MODELLAB_THREADS=1 .venv/bin/pytest -n 0 tests/test_ngram_evaluation.py tests/test_snapshots.py -q --tb=short`. Ready for focused re-review.
