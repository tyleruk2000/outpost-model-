# Optional MiniLM reader

Use the locked Python 3.13 environment on Apple Silicon macOS or Linux with
the exact local model files listed in `assets.py`. Keep only those files in
the source folder, including the original model card. Use plain folders and
regular single-link files. On macOS use `/private/tmp` when working in the
system temporary folder.

With the required packages already cached, prepare the environment offline.

```sh
uv sync --locked --offline
```

Create a separate lab-owned store, then import the original files. The
import prints the complete model's path. Use that path in the next commands.

```sh
uv run --locked --offline python minilm.py import "$source" "$store"
uv run --locked --offline python minilm.py verify "$model"
printf 'Hello, café!' | uv run --locked --offline python minilm.py inspect "$model" --trace 0 5 11 2 383
```

The optional trace arguments select a stretch, layer, head, position and
hidden coordinate, all from zero. The JSON reports one attention row and
one hidden coordinate at each stage. The command checks the full UTF-8
stream and retains only the first 50,000 UTF-16 units. The JSON counts the
units that were left out. Model loading and inspection use the specified
local files. The inspection policy records FP32 eager inference
and the original Rust-backed WordPiece tokeniser. The JavaScript reference
has the same vocabulary and can make different decisions on some Unicode
text.

Run the tests with `uv run --locked --offline pytest -q`. Set
`MODELLAB_MINILM_TEST_ASSETS` to the complete pinned base to include real
encoder tests. To also run the JavaScript control, set
`MODELLAB_MINILM_TEST_XENOVA` to its two pinned tokeniser files and
`MODELLAB_MINILM_TEST_JS_TOKENISER` to the locked JavaScript package's
`dist/tokenizers.mjs`. These controls require a local Node installation.

## Train, stop, continue and measure a local encoder

Start in Terminal at the repository root. These commands use the lab's installed
core interpreter to make the field-station example and the separately installed
MiniLM interpreter to train. Set `source` to your complete local copy of the
pinned upstream revision. The practice folder must be fresh. On macOS use the
physical path to the temporary folder, such as `/private/tmp`.

```sh
repo=$(pwd -P)
source=/absolute/path/to/the/pinned/all-MiniLM-L6-v2
practice=$(mktemp -d "${TMPDIR:-/tmp}/minilm-practice.XXXXXXXX")
practice=$(cd "$practice" && pwd -P)
umask 077
mkdir "$practice/models" "$practice/checkpoints" "$practice/continued" "$practice/inference"
optional="$repo/examples/embeddings/minilm/.venv/bin/python"
core="$repo/server/.venv/bin/python"
# If the locked MiniLM environment lives elsewhere, use its absolute bin/python here.
export PYTHONPATH="$repo/server"
export HF_HOME="$practice/empty-hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir "$HF_HOME"

"$core" examples/embeddings/prepare.py --data-dir "$practice/data" authored > "$practice/bundle.json"
bundle=$("$core" -c 'import json,sys; print(json.load(open(sys.argv[1]))["bundle_id"])' "$practice/bundle.json")
"$core" examples/embeddings/prepare.py --data-dir "$practice/data" minilm-input "$bundle" "$practice/input"

cd "$repo/examples/embeddings/minilm"
"$optional" minilm.py import "$source" "$practice/models" > "$practice/base.json"
base=$("$optional" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$practice/base.json")
"$optional" minilm.py adapt "$base" "$practice/input" "$practice/checkpoints" \
  --run-id 012345abcdef --steps 3 --checkpoint-interval 3 --until-step 2 \
  --trace-last "$practice/update-2.json" > "$practice/start.jsonl"
cat "$practice/start.jsonl"
```

The run ID is 12 lowercase hexadecimal characters. This example takes two
updates with two questions per batch, a constant learning rate of 0.00002,
temperature 0.2, dropout 0.1, seed 7 and one CPU thread. The command saves the
pinned starting weights at step 0 and the planned stop at step 2. Each full
checkpoint contains exact original input evidence (including source text),
tokeniser files, weights, sampled order, random streams, and measured train
and validation observations. AdamW moments start with the first update.
The separate trace records that update's token IDs, masks, scores and loss.

Each checkpoint line records its exact identity, size and full-file SHA-256.
Keep the receipts somewhere you trust. To resume, use the digest recorded
when the file was written. This helper selects that receipt from a JSON-lines
file. Resume requires the recorded software runtime, processor architecture,
OS and Torch thread count.

```sh
step_digest() {
  "$optional" -c 'import json,sys; rows=map(json.loads,open(sys.argv[1])); print(next(r["sha256"] for r in rows if r["event"]=="checkpoint" and r["identity"]["step"]==int(sys.argv[2])))' "$1" "$2"
}
stopped="$practice/checkpoints/step_2.safetensors"
stop_sha=$(step_digest "$practice/start.jsonl" 2)
"$optional" minilm.py resume "$stopped" "$practice/continued" --expect-sha256 "$stop_sha" \
  --until-step 3 --trace-last "$practice/update-3.json" > "$practice/resume.jsonl"
final="$practice/continued/step_3.safetensors"
final_sha=$(step_digest "$practice/resume.jsonl" 3)
printf 'Which radio needs a battery?' | "$optional" minilm.py inspect-checkpoint "$final" \
  --expect-sha256 "$final_sha" --trace 0 5 11 1 383
```

Use `--until-step` for a planned stop at a completed update. If you press
Ctrl-C, continue from the last file with a complete checkpoint receipt. Use a
new output folder if an earlier attempt already wrote one of the scheduled
files. Published files use exclusive names. A failed publication may leave
a private staging item for inspection. With no independently retained digest
the reader can check internal consistency and the original pinned assets.
The saved weights' origin then depends on the copy you supplied.

```sh
"$optional" minilm.py export "$final" "$practice/inference" --expect-sha256 "$final_sha" > "$practice/tuned.json"
tuned=$("$optional" -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "$practice/tuned.json")
lineage_sha=$("$optional" -c 'import json,sys; print(json.load(open(sys.argv[1]))["lineage_sha256"])' "$practice/tuned.json")
printf 'Which radio needs a battery?' | "$optional" minilm.py inspect-tuned "$tuned" \
  --expect-sha256 "$lineage_sha" --trace 0 5 11 1 383
"$optional" minilm.py evaluate base "$base" "$practice/input" "$practice/base-evaluation.json"
"$optional" minilm.py evaluate checkpoint "$final" "$practice/input" "$practice/step-evaluation.json" \
  --expect-sha256 "$final_sha"
"$optional" minilm.py evaluate tuned "$tuned" "$practice/input" "$practice/comparison.json" \
  --expect-sha256 "$lineage_sha" --compare-base "$base"
"$optional" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["paired"]); print({k:v["success_at_3"] for k,v in d["compact"]["splits"].items()})' "$practice/comparison.json"
```

The export contains the FP32 inference weights, original model card and
configuration and tokeniser files, plus the lineage record. The checkpoint
retains the training data and optimiser. For a private corpus, explicitly
add `--confirm-private` when projecting the corpus and exporting tuned
weights. The tuned inspection uses the lineage digest from the export
receipt and checks every payload, including the model weights.

The comparison measures both encoders on the same train and validation
questions and passages. Each query lists all candidates, their recorded
grade or null, the 384-coordinate dot product and rank or a reason for no
rank. Rank changes count wins, ties and losses on known-answer questions.
Success at three divides hits by the number with labelled answers. A zero
denominator appears as a null rate. The final split stays out of this
measurement. The Python FP32 reader agreed with the JavaScript tokeniser on
20 of 22 reference cases. Greek final sigma and supplementary CJK characters
differed. An inference export here runs with the Python reader.

To check space, run `du -sh "$practice" "$practice/checkpoints" "$practice/continued"`.
A mature full checkpoint on the measured pinned-documents example occupied
about 260 MiB. The export occupied about 87 MiB. Additional saves need space
for each complete file. When finished, print `printf '%s\n' "$practice"`,
open that exact practice folder in your file manager and move it to Trash if
you no longer need its models, receipts and training evidence. The source
model and installed environments live at the separate paths selected above.

From the MiniLM example directory, run the complete optional suite with
`PYTHONPATH="$repo/server" "$optional" -m pytest -q`. In addition to the
reader controls, `MODELLAB_MINILM_TEST_INPUT` selects a verified projected
training bundle and `MODELLAB_MINILM_TEST_AUTHORED` selects the three-question
authored training projection for a separate-process continuation check.
