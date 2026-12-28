# Prepare and train a search encoder in the terminal

Run these commands from the Model lab checkout after installing the lab. They use
the same corpus reader and exact lookup as **Embeddings → Prepare**. Use an empty
folder for the practice data.

```sh
lab_data="$(mktemp -d)"
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" authored
```

Copy the printed `bundle_id` into the next commands.

```sh
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" lookup <bundle_id> BRINE-410
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" export <bundle_id> "$lab_data/field-station.jsonl"
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$(mktemp -d)" import-jsonl "$lab_data/field-station.jsonl"
```

The lookup returns two matching passages from the authored teaching example. The
second lab returns the same corpus and bundle IDs. Use the whole code or passage ID,
or add `--split train`, `--split validation` or `--split final` to limit the lookup.

## Use your own text

Select a directory of UTF-8 Markdown or plain text. Keep related versions in the
same family. Files at the root form one training family. For training, start
with distinct families, for example `train/pumps/priming.md`,
`train/cooking/recipes.md`, `validation/vents/latches.md`,
`final/charts/drying.txt`. Each split has one directory per family. For exact
selection, put a version 1 `sources.json` at the root instead.

```json
{
  "version": 1,
  "source_namespace": "my-notes",
  "source_revision": "first-draft",
  "licence_notice": null,
  "sources": [
    {"path": "notes/pump.md", "family_id": "pumps", "split": "train"},
    {"path": "notes/recipes.md", "family_id": "cooking", "split": "train"},
    {"path": "charts/drying.txt", "family_id": "charts", "split": "final"}
  ],
  "near_matches": []
}
```

Use paths to files you actually have. These names illustrate the layout; they
do not generate documents or labels. A family keeps related sources together.
The current scratch-training recipe needs a grade 2 or 3 useful passage in the
question's training family and a reviewed grade 0 alternative in another
eligible training family. Two folders alone do not establish those grades.
Never relabel a related passage as unrelated merely to make a run start.

Use `preview-local --root <folder>` to see the family assignments and sample byte
ranges. Run `prepare-local --root <folder> --expected-corpus-id <corpus_id>` to
copy the exact previewed corpus. Both commands accept `--max-chunk-bytes` with
512, 768, 1024 or 1536. The default is 768. Add
`--previous-bundle-id <old_bundle_id>` to compare previewed passage identities
with a saved bundle. Exporting copied local text or private labels requires
`--confirm-private`. Export chooses a new file and refuses an existing destination.

Local preparation creates a corpus with no guessed grades. A label-only JSONL
file starts with `{"type":"labels","version":1,"base_bundle_id":"…","corpus_id":"…"}`
and contains the replacement question and judgement rows. Export the example to see
the version 1 row fields. For a new question, `inventory_sha256` is the digest from
`modellab.embeddings.corpus.inventory_digest` over its exact sorted passage IDs.
An explicit no-answer can carry no passage judgements. A changed question or its
grades need a higher `version` and matching `query_version` on its grades. Label-only
imports create a private bundle alongside the base. Question membership and the
passage inventory are tied to the selected corpus ID.

## Stage the pinned Outpost documentation

Stage from a trusted local Outpost checkout that already contains the approved
Git revision.

```sh
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" stage-outpost --repo <trusted-local-checkout>
```

Then use `preview-outpost` and
`prepare-outpost --expected-corpus-id <corpus_id>`. The stage copies the exact
selected documents and MIT licence to the lab's own data folder. The browser uses
this recorded copy. The frozen selection keeps direct bodies of approved headings.
The grades distinguish weak heading evidence from reviewed unrelated chunks.

If the lab reports a damaged stage, open the lab data folder you supplied with
`--data-dir`. Move its `embedding_corpora/staged/outpost-docs` folder to a new
backup location outside the lab data folder. Run `stage-outpost` again with
the same lab data folder and the trusted checkout.

## Train a real encoder on the example

Preparation saved text and judgements. This next command changes actual model
parameters. Use the separate `lab_data` folder created above, with no app or
other training process using it. Keep this terminal open so its variables remain
available. Replace the quoted placeholder with the `bundle_id` printed by
`authored`.

```sh
encoder_bundle='paste the printed bundle_id here'
uv run --project server --offline --no-sync python examples/embeddings/scratch.py \
  --data-dir "$lab_data" train --bundle "$encoder_bundle"
```

The default recipe makes 24 updates on the CPU and saves full states at 0, 12
and 24. **Step 0** has random initial weights; it lets you measure what changed.
Each update uses up to two selected questions, their known answers and permitted
reviewed alternatives. A smaller batch can finish a pass through the questions.
The result prints a `run_id`, status, saved steps, measured run storage and
recorded elapsed time. Use those actual values; a quick run does not
establish that its search is good.

### Follow a saved question through the numbers

Set `encoder_run` to that printed run ID. This opens the initial saved state,
encodes a question and records the next update on a separate copy. It writes
one new trace file; choose another filename if that file already exists.

```sh
encoder_run='paste the printed run_id here'
uv run --project server --offline --no-sync python examples/embeddings/scratch.py \
  --data-dir "$lab_data" inspect --run "$encoder_run" --step 0 \
  --query prime-brine-pump --coordinate 7 \
  --trace-output "$lab_data/initial-encoder-trace.json"
uv run --project server --offline --no-sync python examples/embeddings/embedding_numpy.py \
  --trace "$lab_data/initial-encoder-trace.json" --coordinate 7
```

Inspect returns the retained character tokens, real-token mask, attention,
hidden rows and pooled vector for your selected question. The replay uses the
next batch chosen by the saved sampler, which can contain different questions.
The trace file contains both calculations: `--query` selects the pooling
example, and `--coordinate` selects the coordinate to examine, without changing
that batch. The NumPy exercise independently calculates the mean, length,
cosine scores and contrastive loss from that recorded trace. It
reports measured differences and checks its stated numerical tolerance. It
does not retrain the model or recreate an entire encoder in NumPy.

### Compare what training changed

```sh
uv run --project server --offline --no-sync python examples/embeddings/scratch.py \
  --data-dir "$lab_data" evaluate --run "$encoder_run" \
  --earlier 0 --later 24 --query align-noon-shadow
```

This command ranks the same passages for one validation question with
each saved model. Compare the first known answer's rank, passage IDs, grade
coverage and omitted input tokens. The first-known rank is measured over the
full candidate list; only the top three rows are printed by default. A smaller
rank number is better for that question; it can also stay unchanged or get worse.
To read a result's actual text, copy its passage ID into this command:

```sh
encoder_passage='paste a returned passage_id here'
uv run --project server --offline --no-sync python examples/embeddings/scratch.py \
  --data-dir "$lab_data" inspect --run "$encoder_run" --step 24 \
  --passage "$encoder_passage"
```

### Change temperature without changing the saved run

```sh
uv run --project server --offline --no-sync python examples/embeddings/scratch.py \
  --data-dir "$lab_data" next-update --run "$encoder_run" --step 12 \
  --alternate-temperature 0.4
```

This command replays the next update from step 12 twice, changing only
the temperature in the alternate copy. Neither replay advances the saved run.
Compare the allowed choices, positive probability mass, loss, gradient and
actual AdamW change. It cannot replay beyond the final scheduled step.

For a stopped run with work remaining, `resume --run "$encoder_run"` continues
from its latest complete saved state. A completed run has nothing left to
resume. Keep the saved corpus bundle in this working folder: query inspection,
comparison, replay and continuation verify it. Its original source folder need
not remain mounted. Manual text embedding can use the saved weights and token
table independently of that catalogue bundle.

The command entry point is [scratch.py](scratch.py). These commands exercise
the lab's hand-written PyTorch encoder without the browser. They use the lab's
saved format and are not an exported model for Outpost.
The [visual encoder lesson](../../docs/embedding-training.md) explains
each calculation and links it to the wider workflow.

## Compare frozen development retrieval

The [evaluation command](evaluate.py) compares two passage inventories and a
separate Outpost hybrid fixture. The accompanying [staging command](stage_development.py)
verifies each input against the frozen receipts. Use a fresh local directory
and a read-only source checkout of Outpost containing commit
`2ff2e7f16f9c621bedce2c154d15fdc171b2ce92` and the pinned dependencies.
The sample uses macOS arm64, the installed Node 26.13.1, the app's core
Python and the separately installed offline MiniLM Python 3.13. The OS
sandbox must be able to refuse network sockets.

Provide the previously prepared public Outpost documentation and authored
MiniLM selection files, the exact tuned FP32 artifact from Phase 4C, and the
per-channel ONNX candidate and passing worker report from Phase 4D. Use the
shipping model from the verified worker stage and keep prior conversion
reports intact. The commands check exact hashes before measuring. A
different toolchain, candidate or text selection requires a separate
versioned comparison.

```sh
measurement_root="$(mktemp -d)"
core_python="$PWD/server/.venv/bin/python"
export PYTHONPATH="$PWD/server"
export MODELLAB_THREADS=1

"$core_python" examples/embeddings/prepare.py --data-dir "$measurement_root/scratch" authored
# Use the printed bundle ID in this command.
"$core_python" examples/embeddings/scratch.py --data-dir "$measurement_root/scratch" \
  train --bundle "$authored_bundle" --steps 24 --checkpoint-interval 24 \
  --seed 7 --batch-queries 2 --learning-rate 0.003 --temperature 0.2 --dropout 0

"$core_python" examples/embeddings/stage_development.py \
  --outpost "$outpost_source" --output "$measurement_root/outpost" outpost-app
"$core_python" examples/embeddings/stage_development.py \
  --outpost "$outpost_source" --output "$measurement_root/inputs" inputs \
  --node "$verified_node" --docs-selection "$docs_selection" \
  --authored-selection "$authored_selection"
```

The staged app's `stage-receipt.json` is pinned three times, as `_STAGE_SHA` in
`stage_development.py`, as `OUTPOST_STAGE_SHA` in `evaluate.py`, and as
`OUTPOST_STAGE_SHA` in `runtime/embeddings/hybrid-eval.mjs`, which checks the
receipt and every file it lists before each hybrid run. It lists the path, size and SHA-256 of each
file, and the target of each link, in the pinned Outpost sources and in every
installed package the server's dependencies reach in the checkout's
`node_modules/.pnpm`. It pins what is installed, not the lockfile: two
installs from the same `pnpm-lock.yaml` match only if their installed files
match. It leaves out pnpm's `node_modules/.bin` shell scripts, which name the
folder the packages were installed in and which the rerun never runs; the
staging command does not copy them. It records no file times or permissions.
On 26 December 2026 staging from the owner's install, and from a fresh
offline install of the same lockfile in another folder (`pnpm install
--offline --frozen-lockfile --ignore-scripts`), gave the same receipt,
`29c31c1e…`. A stage made before that day still holds those scripts in its
receipt and is refused; stage it again. `evaluate.py` compares the receipt's
SHA-256 with its own copy of the pin before it measures anything, so a
missing or different receipt stops the run at once and says to stage the
app again; the lab's rerun says the same.

Write `comparison.json` in your measurement folder. Its fields are explicit
local paths. Replace each angle-bracket value with the corresponding
absolute path. The stage commands above produce the first two paths.

```json
{
  "outpost": "<private staged Outpost app>",
  "inputs": "<private frozen inputs directory>",
  "worker": "<verified worker stage>",
  "shipping": "<verified worker stage/reference>",
  "candidate": "<per-channel 4D ONNX candidate directory>",
  "compatibility": "<passing per-channel 4D worker-comparison.json>"
}
```

Run the comparison once in an otherwise quiet window and keep the timed
trials in its new output folder. Use the scratch run ID printed by the
training command. The pass uses three matched warm rounds and starts a fresh
worker for each cold first search. File-system caches may already be warm.

```sh
"$core_python" examples/embeddings/evaluate.py \
  --config "$measurement_root/comparison.json" --output "$measurement_root/report" \
  --node "$verified_node" --optional-python "$minilm_python" \
  --base "$base_assets" --tuned "$tuned_assets" \
  --scratch-data "$measurement_root/scratch" --scratch-run "$scratch_run"
```

The command writes all seven vector observations, both index build
receipts, all six hybrid trials and a combined report with each metric's
denominator and coverage. Save the separate compatibility pass and failed
conversion report alongside them.

To rerun from Evaluate encoder, point `MODELLAB_DEVELOPMENT_EVAL_CONFIG`
at a local JSON file with `core_python`, `node`, `optional_python`,
`base`, `tuned`, `scratch_data`, `scratch_run` and `config`. These
values match the command arguments above, including the full path to
`comparison.json`. The lab stores completed reports under its managed
MiniLM exports folder. Opening a report reads saved results without
loading model files. The rerun has a 10-minute time limit
(`_RERUN_SECONDS`); on 28 December 2026, with the Mac's load average
between 60 and 96, it took 265 s and 279 s. One that reaches the limit, or
stops with an error, keeps nothing: the next rerun starts from the
beginning, and the comparison saved before stays as it was.

Run by hand, `evaluate.py` starts each tool under
`runtime/embeddings/offline.sb`, which refuses network connections but not
file writes. Started from the lab, the whole rerun runs under a profile that
also refuses file writes outside the rerun's own job folder
(`confined_profile` in `server/modellab/embeddings/development_routes.py`,
switched by `_CONFINE_WRITES`). The profile limits what the rerun's own
processes write; a macOS service they ask to save something, such as the
preferences service, writes as itself and is not limited. The rerun is
offered only on macOS. To check it again with the real tools, with
the configuration above set, run from `server/`:

```sh
MODELLAB_TEST_REAL_CONFINED_RERUN=1 uv run pytest \
  tests/test_development_embedding_routes.py -k real_rerun
```
