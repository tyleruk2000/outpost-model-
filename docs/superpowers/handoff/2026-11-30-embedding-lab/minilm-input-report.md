# MiniLM A1 input preparation

Implemented on `main` at base `57546842cff58d4d6b420142bf6628c3c0f6cabf` with the previously verified MiniLM reader at `5a21207`. The implementation is ready for independent review at the input-preparation boundary.

## Reusable interface

- `modellab.embeddings.minilm_inputs.project_minilm_input(bundle: PairBundle) -> tuple[bytes, bytes]` takes a verified immutable bundle and returns exact canonical `bundle.jsonl` and canonical `selection.json` bytes in that order. The parent loads through `store.load_pair_bundle` and can rederive these two bytestrings for admission and continuation. The selection reuses the scratch split evidence and judgement digest. The supporting change in `server/modellab/training/embedding_input.py` makes `split_evidence` public with its original scratch wire unchanged.
- `prepare.py --data-dir DATA minilm-input BUNDLE_ID OUTPUT [--confirm-private]` verifies the stored bundle, then publishes both members to an explicit fresh 0700 directory with 0600 files. It reports bundle/corpus IDs, exact bundle and selection SHA-256, private flag and both query/passage counts. A private bundle requires explicit confirmation. The command pins the parents without following links, rereads staged contents, uses exclusive directory publication and checks the published directory and files. A detected change during rename is reported and an owned, recognisable publication is cleaned up. An existing destination is preserved. Use a canonical parent path on macOS, e.g. `/private/tmp` for its temporary directory.
- `inputs.read_minilm_input(path: Path) -> MinilmInput` retains immutable typed training and evaluation records and exact `bundle_jsonl` and `selection_json` bytes, with independent SHA-256 values. It opens only the two fixed regular single-link members, checks member and directory identity, accepts canonical UTF-8 JSON with exact schemas and checks IDs, type/size bounds, split inventories, exact section passage unions, shared texts and supported training grade references. The byte digest checks self-consistency. The parent is responsible for proving that the selection was produced from an admitted PairBundle. The original JSONL stays opaque in the optional reader. A standard-library-only subprocess reads this projection successfully.
- `inputs.prepare_training_input(input: MinilmInput, encoder: MiniLM) -> PreparedTrainingInput` returns typed queries and passages with exact outer-marked IDs, the canonical `manifest_json`, its `prepared_sha256`, the exact selection and four-file tokeniser digests, and `counts`. It tokenises each projected train passage and question once. A literal marker retains the reader's existing real-position behavior. Question tokenisation failures take precedence over candidate usability. Every positive must survive. Unusable negatives drop only their edges and a question requires one remaining negative. A2 must refuse training from an empty prepared receipt before creating an optimiser or publishing step 0.

The source JSONL and the prepared manifest each have an 8 MiB limit, and the selection has a 16 MiB limit. The parser caps questions at 200, passages at 512, judgements at 25,000, query text at 2,048 UTF-8 bytes and passage text at 1,536 UTF-8 bytes. Prepared inputs must fit one 1–254-content-token stretch with zero omitted UTF-16 units.

Exclusion rows are sorted by item ID and have `{id,reason}`. An input gets one of `omitted_utf16`, `overlength`, or `empty_content` in that precedence. A question may additionally get `unusable_positive` or `no_usable_negative`. Negative edge exclusions have `{query_id,passage_id,reason}`, sorted by those two IDs, and record the negative passage's tokenisation reason. The edge diagnostic includes unusable edges from excluded questions too. All usable training passages remain in the prepared manifest for evidence, including any passages whose questions were excluded. The candidate union for an update comes only from the surviving queries' exact positive and negative ID sets. The empty receipt carries the same evidence and zero retained rows.

## Measured offline controls

Used the locked interpreter `/private/tmp/modellab-minilm-reader-env/bin/python`, Python 3.13.5, Torch 2.15.0, Tokenizers 0.22.2, Transformers 4.57.6 and safetensors 0.8.0, with a single CPU thread. The prior verified imported base was reopened from `/private/tmp/modellab-minilm-reader-offline.favWHebM/store/all-minilm-l6-v2-1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The original model weights hash is `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. The complete verified asset receipt reported 91,578,415 bytes and model card hash `dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0`. The four-file tokeniser hash is `78a3daa92dcec076e80baaa628a6553bcbd0b431a214eb02d72c8b5672e69e09`.

The authored example was saved through the normal CLI. The pinned 768-byte Outpost corpus was compiled through the CLI from a disposable copy of the previously staged documentation at `/private/tmp/modellab-embedding-corpus-cli-wc354e6n/data-a/embedding_corpora/staged/outpost-docs`. Its revision is `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. Neither the live Outpost tree nor owner data was accessed. The core output is under `/private/tmp/modellab-minilm-input-accept.HLAXMF`. The cache started and stayed empty with offline settings. No model inference, training updates, or downloads were used in the preparation controls.

| Actual quantities | Authored | Pinned Outpost |
| --- | ---: | ---: |
| Eligible → retained training questions | 3 → 3 | 9 → 9 |
| Projected → retained training passages | 7 → 7 | 13 → 13 |
| Permitted → retained positive edges | 4 → 4 | 13 → 13 |
| Permitted → retained negative edges | 14 → 14 | 9 → 9 |
| Excluded questions / passages / negative edges | 0 / 0 / 0 | 0 / 0 / 0 |
| Content tokens in training questions | 9–15 | 2–9 |
| Content tokens in training passages | 18–31 | 40–201 |
| Evaluation train / validation questions | 3 / 3 | 9 / 22 |
| Evaluation passages | 11 | 45 |
| Final questions preserved only in source | 2 | 3 |
| Original sources / passages / judgements | 15 / 15 / 120 | 10 / 48 / 54 |
| JSONL / selection / prepared bytes | 50,310 / 12,197 / 3,747 | 138,445 / 104,195 / 13,047 |

Three fresh CLI exports per corpus gave identical receipts, source JSONL and selection bytes. Reopening the last two projections and preparing them again reproduced their exact prepared bytes. Both source JSONLs keep their original MIT notice whose verified digest is `3d131d62d2aed44f17893f325cfda6c2028c2c2cb395e75a7584df284f42c018`. The original full bundle preserves source locations, provenance, labels and final questions. Final question rows and inventories stay out of the projected training and evaluation sections. The final split's aggregate evidence remains in the exact selection schema.

| Identity | Authored | Pinned Outpost |
| --- | --- | --- |
| Bundle ID | `pair_7babd839245764c6fa2f41246e2b2d887073bd2942428b47a87436170b27164e` | `pair_3a53f65b2a1f1cd23c0e2db69e940765668bd22bea35a90b49b9710cad708659` |
| Corpus ID | `cor_e2dd0d9b397688cfeb4d4099affda6cb9c7bda8706c4f79eac9ba06239f741de` | `cor_d542a6d53fe622200e2b5fe6c95061311be3ca7460cde6709fa8df4abb3e110a` |
| Bundle SHA-256 | `2fa95f9095856d6e606f26f897afb325d40e3aa59fd406580a1367c25f5d864d` | `6d79f13898da60c92e26c16103423e24229e6641923015152621f5c087f959d2` |
| Selection SHA-256 | `249e9b507e406e56244cb643b2211e3fe3440ac689da6de8287ef87a154906b2` | `9a1de78fb1bd0faee0562ab9d315b404d5832a60064dbec3a0fc1b60712f904f` |
| Prepared SHA-256 | `69d2503ca654d2195d34f2d27e2c8df82343058dfb75ba7a71f686a639e83736` | `a4b4edc727dac26c8356cd08d0eae9a41cea3103eb98bbcaf5ae963b68904f76` |

## Verification

- The initial test-first runs showed 5 core failures from the missing projection module or command and 28 optional failures from the missing parser/preparation module. Further regression tests reproduced an extra staged member being published, data lingering after a parent rename and an asset exception escaping when rejecting a parent-reference path. The final checks below covered their fixes.
- Fresh focused core result was **104 passed** in 10.75 seconds using `PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1 uv run --offline pytest -q -n 0 tests/test_minilm_inputs.py tests/test_embedding_corpus.py tests/test_embedding_training.py` in `server/`.
- Fresh isolated optional result was **78 passed** in 3.02 seconds using the locked Python with `PYTHONPATH` removed and `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, including the actual local MiniLM, Xenova, and offline JavaScript tokeniser fixtures.
- Synthetic controls exercised unknown and weak-zero grades, a valid grade-two second positive, an unrelated query's candidate, same-ID text mismatch, malformed keys/types/IDs/references, oversize members, exact byte tampering, private confirmation, fresh and linked outputs, modified staging and path replacement, literal `[PAD]` and `[MASK]`, empty token content, 254/255 content tokens, omitted UTF-16 taking precedence and an all-ineligible receipt. Literal padding text and appended padding had different mask values in an observed real batch from the generated reader fixture. Tokenisation call counting also verified one call per distinct projected passage and one per training question.
- `git apply --check --reverse /private/tmp/modellab-minilm-input.diff` and the six SHA-256 records checked against the working tree. The scoped patch is 55,520 bytes with SHA-256 `c188ca0cdbff6fd0d14c9936ebf705dbf4c97b4769fece2317d2403b5bc45625`. The owned file hashes (local evidence: `/private/tmp/modellab-minilm-input-owned.sha256`) and scoped patch (local evidence: `/private/tmp/modellab-minilm-input.diff`) are available for independent review.

The isolated acceptance and focused tests cover A1. Whole-repository gates and independent review belong to the parent integration pass.

## Correction 1 after independent review

The corrections below supersede the original cleanup description. The source/selection/preparation wire and the scratch helper are unchanged.

- The optional reader accepts an empty evaluation inventory for a question whose split produced no passages. Both training label lists remain nonempty. The reader still compares the empty list's inventory digest against the split evidence, checks the split passage count and requires grade IDs to be present in the inventory. A saved local PairBundle with an all-corpus validation question and a comment-only validation source now exports and reopens through the isolated optional reader with one validation question and zero inventory passages.
- The terminal prepares the receipt before publication and reopens the intended parent and output after verifying both final payloads. It compares the opened directory identities and privacy before returning that receipt. The review probe that moves the parent after the final payload read now produces failure.
- An unconfirmed publication gets a failed receipt and a recovery message that a private staged or published copy may remain. The command preserves these copies for inspection. It performs no destructive cleanup through the requested output name or generated staging name. This also preserves unrelated contents introduced during a detected conflict. Tests cover parent moves during staging, rename and final payload verification, linked, modified or extra staged members, and the competing directory that replaced the output after the old cleanup identity lookup.

The three review regressions were run before the correction. They failed because the optional parser rejected the empty evaluation inventory, publication returned success after the final-read parent move, and failure cleanup deleted the independent replacement's `keep.txt`. Fresh focused core verification passed **107 tests in 10.55 seconds**. The locked reader suite, including the actual local model and offline JavaScript controls, passed **81 tests in 3.82 seconds**. The same explicit core `PYTHONPATH`, uv cache and one-thread settings from the original verification were used. The optional check again removed `PYTHONPATH` and used the empty offline Hugging Face cache.

Fresh actual exports live under `/private/tmp/modellab-minilm-input-correction1.WsBy9U`. Both CLI receipts and both projected files matched the original copies byte for byte. The actual verified offline tokeniser reproduced both prepared manifests. Authored retained 3 questions, 7 passages, 4 positive edges and 14 negative edges. Pinned Outpost retained 9 questions, 13 passages, 13 positive edges and 9 negative edges. All three exclusion counts were zero in both. Evaluation retained 3 train and 3 validation questions with 11 passages for authored, and 9 train and 22 validation questions with 45 passages for pinned Outpost. Both directories and their members retained 0700/0600 permissions respectively. Selection hashes remain `249e9b507e406e56244cb643b2211e3fe3440ac689da6de8287ef87a154906b2` and `9a1de78fb1bd0faee0562ab9d315b404d5832a60064dbec3a0fc1b60712f904f`. Prepared hashes remain `69d2503ca654d2195d34f2d27e2c8df82343058dfb75ba7a71f686a639e83736` and `a4b4edc727dac26c8356cd08d0eae9a41cea3103eb98bbcaf5ae963b68904f76`.

- Original scoped patch (local evidence: `/private/tmp/modellab-minilm-input.diff`) retained SHA-256 `c188ca0cdbff6fd0d14c9936ebf705dbf4c97b4769fece2317d2403b5bc45625`.
- Correction-only patch (local evidence: `/private/tmp/modellab-minilm-input-fix1.diff`) is 19,453 bytes with SHA-256 `5c943192d4066a392160ad6f33d70bb95f6169433b4ca4c2a99a5ee5cec36a70`. It applies in check mode to the archived original package and reverse-applies in check mode to the working tree.
- Final scoped patch (local evidence: `/private/tmp/modellab-minilm-input-final.diff`) is 63,647 bytes with SHA-256 `2d275f2ea8062613a6e44348e3330155f1072b775a1e3d6352fc84037454c41d`. It reverse-applies in check mode to the working tree. All six final file hashes (local evidence: `/private/tmp/modellab-minilm-input-final-owned.sha256`) were checked against their paths. The whitespace check passed.

This correction is ready for independent re-review. The work stayed within the owned A1 files.
