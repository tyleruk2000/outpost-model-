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
