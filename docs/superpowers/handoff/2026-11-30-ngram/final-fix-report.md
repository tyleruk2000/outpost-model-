# N-gram final review fixes

Base `adb20c7` on `claude/friendly-edison-ja2seg`. This wave covers both Important findings in `final-review.md`, tracked as `lab-4gh.1.1.7` and `lab-4gh.1.1.8`. All checks used temporary fixture data and the installed local server environment.

## Encoder checksums and vocabulary

Each cache reader now keeps the encoder's shard lengths and SHA-256 digests from the inventory used to open it. Its file-size check and its resident array or memory map use the same open descriptor. During evidence capture, one bounded pass over each opened split verifies the stored little-endian bytes per physical shard, checks each ID against the frozen tokeniser's vocabulary and calculates the existing canonical digest of ordered unsigned 32-bit little-endian IDs. The canonical digest continues across shard boundaries. A cancellation check runs before each slice. Hand-supplied tensors and in-memory IDs receive the same vocabulary and canonical digest checks.

Read-only evaluation retains the original shard boundaries and checksums alongside its immutable ID buffers. The digest and scoring windows use those buffers. A conflicting checksum or an ID outside the vocabulary produces `input_evidence_mismatch` naming the affected split and offering restoration or encoding at a new token location. A verification failure precedes model publication, GPT admission or continuation rewind. Legacy GPT chains keep their previous evidence status.

The integration regression makes a same-size, in-vocabulary edit to a closed training or validation shard before either fit. In both cases the N-gram job fails and the GPT admission returns HTTP 409. Both catalogues stay empty. Restoring the original bytes allows a real N-gram and a two-step Tiny GPT to finish. All three scores use the first 128 held-back targets, checked against an independent encoding of the validation text by digest and by the first eight reported IDs. Another paired test makes the encoder disagree with the otherwise matching model and buffer records on each split and checks all token files survive the refusal byte for byte. Two more cases restore the pathname after opening damaged IDs and exercise resident and mapped readers.

The integrity check assumes the lab's existing replacement-file publication contract for an active mapped reader. The evaluation buffers are immutable even if the underlying file changes in place. The encoder checksums establish local consistency with the existing inventory.

## Tokeniser ownership

The fit job checks the chosen dataset ID against the already opened tokeniser catalogue entry at its checking stage, before reading the vocabulary payload, opening the model collection, scanning text or encoding either split. A foreign or missing owner yields `ngram_tokeniser_dataset` with guidance to choose or train a tokeniser for that dataset. The regression uses a private BPE tokeniser and another public dataset. It checks the terminal API refusal, the empty model collection and the absence of an encoded cache. The matching private fit still requires consent for continuation after removal of both sources.

## Verification

From the repository root, the same command first reproduced all seven original cases on the unfixed product (**7 failed, 94 deselected in 1.87 s**) and then passed them (**7 passed, 94 deselected in 1.85 s**).

```sh
PYTHONPATH=$PWD/server MODELLAB_THREADS=1 server/.venv/bin/python -m pytest -n 0 -q --tb=short server/tests/test_input_evidence.py server/tests/test_ngram_evaluation.py server/tests/test_ngram_service.py -k 'changed_cache_before_either or reopen_checks_encoder or outside_the_frozen_vocabulary or another_datasets_tokeniser'
```

The two additional pathname-restoration tests also failed on a temporary extraction of `git archive adb20c7 server/modellab` (**2 failed, 16 deselected in 0.28 s**). The command below ran from the temporary directory, with `repo` resolving to the repository and `original` to the extracted tree. Both cases accepted the damaged opened reader on that revision.

```sh
PYTHONPATH="$original/server" MODELLAB_THREADS=1 "$repo/server/.venv/bin/python" -m pytest -n 0 -q --tb=short "$repo/server/tests/test_input_evidence.py" -k checksum_uses_open_ids
```

The following command passed **287 tests, one skipped in 44.22 s** on the first green implementation. On the final files, including the two additional cases, it passed **289 tests, one skipped in 44.32 s**. The skipped check reads Linux's `/proc/self/maps` on macOS. These suites include post-admission queue changes, continuation refusal before rewind, the following queue item, legacy restarts, full checkpoints and snapshots, external shard placements, multi-shard canonical hashing and private consent after source removal.

```sh
PYTHONPATH=$PWD/server MODELLAB_THREADS=1 server/.venv/bin/python -m pytest -n 0 -q --tb=short -rs server/tests/test_input_evidence.py server/tests/test_ngram_service.py server/tests/test_ngram_evaluation.py server/tests/test_encoded.py server/tests/test_shards.py server/tests/test_queue.py server/tests/test_snapshots.py server/tests/test_data_locations.py server/tests/test_docs.py
```

## Frozen source and test files

```text
0d2a3986a6433fc9f2c735cb642388648db28c5ad248bcc60017580f3145f11c  server/modellab/datasets/encoded.py
44c3bd8dfc595f20d7612459fcbe6db7d5cfc79d1eca15ce4feae2d94fb10e79  server/modellab/datasets/input_evidence.py
76ebb8f5f8c0de6ca60ffde7b93f56bd44dde8f311c0e11b5d26f8f782359fa6  server/modellab/datasets/shards.py
854582aab23d4f14b445cf964200d3cc7cb2847510939d5ec958871c7227c5ed  server/modellab/ngram/evaluation.py
c08e1320bb704ebef5de538fabbe8cb26d9fdec1a1a39fa26e1aa1bac4e95206  server/modellab/ngram/service.py
0510b7696b791a7285e9fc69b0b786f4198f7a26ef0979326cc8a48a1bea2098  server/modellab/training/loop.py
f4bc2e57f309ff9426e6ceb140a58a25b833a0d94b38d4067b9009581ad04d19  server/modellab/training/worker.py
d3b3bd8f026becab18272ecc51c206190f4136793a895049831333c622dd2206  server/tests/test_input_evidence.py
5d80a34eb3d0113847a0c2bd9c48b9a7719ef998bdbb215baee8f6ec6ceb6d6a  server/tests/test_ngram_evaluation.py
1e53bed9de8ae9bc7c08c60436ef40673e073c0c7f1a23dfaa67d084da185550  server/tests/test_ngram_service.py
```
