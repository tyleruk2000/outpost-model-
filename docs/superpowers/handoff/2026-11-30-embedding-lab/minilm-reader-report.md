# MiniLM reader implementation and offline evidence

Independent re-review pending. Original implementation base `ac24df096fb6e77239a0d980ce449da0386438da`.
The changes are confined to `examples/embeddings/minilm/`. The source is
frozen below, with correction round 1 evidence appended. No commit was made.

## Entry points and numerical interface

- `python minilm.py import SOURCE STORE` verifies the exact pinned
  allowlist and stages a private copy under an existing, explicit lab-owned
  store. It exclusively renames the complete copy to
  `all-minilm-l6-v2-1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. A previous
  destination, including an empty one, survives. Files are read-only, verified
  again at load and closed after the checked-byte read. The pinned original
  model card and notice remain with the imported bundle.
- `python minilm.py verify MODEL` loads the verified actual pinned BERT and
  reports its asset receipt and architecture. `python minilm.py inspect MODEL
  [--trace STRETCH LAYER HEAD POSITION COORDINATE]` reads UTF-8 on stdin and
  reports actual tokenisation, pooling and any requested trace. Both default
  to one CPU thread and accept `--threads N`.
- `assets.import_base(source: Path, store: Path) -> Path` is the reusable
  import. `assets.verify_base(path: Path) -> AssetReceipt` verifies all file
  bytes without retaining the weights. Asset reads and copy operations use
  directory descriptors with no link following, refuse nonregular and
  hard-linked entries, cap each read at its pinned size, compare content and
  metadata at the read, and check the fixed tree. This standalone project takes
  explicit operator folders. Parent server admission and its separate
  `path_policy` binding remain part of the later adapter.
- `reader.load_base(path: Path) -> MiniLM` returns an evaluable concrete
  `BertModel` together with its verified Rust-backed fast WordPiece tokeniser,
  architecture and asset receipt. The loader constructs BERT directly in
  memory from checked bytes, with no automatic architecture chooser, Hub URL,
  remote code, alternative weight loader or reverse path lookup. It uses
  explicit pointwise config checks, shape and dtype checks against the
  model's state dictionary, safetensors bytes and strict state assignment.
  It validates the complete vocabulary and original special-token IDs.
- `MiniLM.tokenise(text) -> Encoding` gives IDs and actual piece spellings,
  the original outer markers, content count, retained and omitted UTF-16 unit
  counts and the actual per-stretch IDs and half-open content spans. It has a
  50,000 UTF-16 unit prefix limit. Python passes a replacement scalar for
  a lone UTF-16 surrogate to its normaliser, which drops it. Leaving a
  placeholder until normalisation preserves special-token splitting.
- `make_batch(tuple[Stretch, ...]) -> Batch` returns CPU int64 input IDs,
  attention mask and zero type IDs. Right padding is marked by position; an
  actual literal `[PAD]` in source text is a real position. Empty text has one
  stretch containing both markers. `masked_mean_unit(hidden, mask) -> Pool`
  and `forward_pool(model, batch, *, trace=False) -> (Pool, BertOutput)` are
  differentiable. The future trainer can use `MiniLM.model`, admit only
  nonempty single stretches with zero omitted units, construct batches and
  optimise from `pool.vector`. Admission, training and checkpoint state are
  outside this increment.
- `MiniLM.embed(text, *, trace: TraceSelection | None = None) -> Embedding`
  requires evaluation mode, embeds unpadded individual stretches with both
  real markers, and returns each stretch's mask, type IDs, masked mean, L2 norm
  and unit vector. A single stretch produces its own result. For multiple
  stretches the result includes the sum of each unit vector times its content
  count, the norm of that sum and its normalised vector. It also reports the
  weighted mean and its norm for inspection. Policy
  `fp32-eager-rust-wordpiece-stretches-v1` keeps this CPU arithmetic and
  tokeniser identity distinct from the built-in Outpost worker.
- Trace selection uses one available stretch, one layer in 0–5, one head in
  0–11, one valid position in 0–(stretch length − 1) and one coordinate in
  0–383. Noninteger or out-of-range values yield
  `Choose a trace <field> between 0 and <last>.` before inference. The
  returned trace contains one attention row of at most 256 floats, seven
  hidden-stage scalars and three raw token/position/type embedding scalars.
  Ten small integers describe the selection and tensor shapes. The trace
  JSON alone is bounded by 8 KiB (at most 266 finite numerical scalars).
  The selected eager forward transiently retains at most 18,874,368 bytes
  of raw attention arrays and 2,752,512 raw hidden-state bytes. Other
  stretches request neither attention nor hidden states. The result
  contains no full attention matrix or full hidden-state tensor. Pool vectors
  and IDs are separate from that trace bound.

## Pinned assets and unchanged tokenisers

- The source and parity inputs are in
  `/private/tmp/modellab-minilm-reader-assets/{source,xenova,node-package}`.
  Acquisition receipts are in `/private/tmp/modellab-minilm-reader-acquisition.log`.
  The 11 Sentence Transformers files total 91,578,415 bytes at revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0. Three small
  files were reused from verified local metadata. The other exact allowed
  files were fetched only in explicit preparation from their pinned Hub URL.
  The original 90,868,376-byte safetensors file has raw/LFS SHA-256
  `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`.
  `assets.py` records all sizes and original Git-blob/LFS identities.
  The fresh `actual.json` below contains all 11 raw SHA-256 values.
- The two separately staged Xenova files are revision
  `751bff37182d3f1213fa05d7196b954e230abad9`, Apache-2.0. Its 711,661-byte
  `tokenizer.json` SHA-256 is
  `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`.
  Its 366-byte `tokenizer_config.json` SHA-256 is
  `9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3`.
- At Outpost commit `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`, the
  read-only worker source, stretch implementation, built-in manifest and
  pnpm lock blobs are `4cb1722ec0dd72cb3eec3a7b3a7b7594898cd46a`,
  `abaf64111ca107434eb2a7fbb22cfb1fa21c2afc`,
  `f903230d290f7257abd1d1a0484ad18c10e0eae4` and
  `f17c32842ef2d85577d8fc6bde39843de4a5d803`. The lock pins
  `@huggingface/tokenizers@0.2.0` with SHA-512 integrity
  `LidMHe1FpcSYH4vcSjXooda34pC0M8m1gmDOv7SQi6Iv+ib1zX7J3sHBCC9/3FPCkn2k1b55FneVqMRxrr99pg==`.
  The existing local pnpm content-addressed index at that key verified
  installed per-file bytes and SHA-512 for all 80 package entries. A
  separate copy of the ESM interpreter used by the worker's import was
  staged with its original package notice and metadata. That ESM file is
  98,937 bytes, SHA-256
  `1c4a848f86156201c033d6cd08c4cf81ae1088552acec3367f31ef086edf5af0`.
- Actual Node 26.13.1 using that ESM and the two verified JSONs matched the
  full 30,522 ID-to-piece vocabulary and 20 of 22 input controls for IDs,
  markers and omitted UTF-16 units. Matched controls covered empty and
  whitespace input, punctuation, precomposed/decomposed accents, unknowns
  and literal special spellings, positions at 253/254/255/509 content
  tokens, Unicode controls, private use and isolated surrogates, and before,
  at and after a split surrogate pair on the 50,000-unit boundary.
- Two measured differences remain. For `ΟΣ`, Rust BERT normalisation
  produces `οσ` and IDs `[101,1169,29733,102]`. JavaScript's whole-string
  case conversion produces `ος` and IDs `[101,1169,19579,102]`. For
  `𠀀z`, Rust BERT normalisation produces ` 𠀀 z` and IDs
  `[101,100,1062,102]`. The JS Chinese-character loop uses UTF-16 code
  units and leaves `𠀀z` joined, giving `[101,100,102]`. Both differences
  are asserted in the test. Future 4D worker vector verification needs to
  run the actual unchanged worker with its own IDs and vectors, retaining
  both differences when comparing against the native Python policy.

## Actual model measurements

Fresh Python 3.13.5 interpreter with Torch 2.15.0, Transformers 4.57.6,
Rust Tokenizers 0.22.2 and safetensors 0.8.0. Apple Silicon macOS 15.6.1.
One Torch CPU thread, FP32 eager attention. The raw safetensors has 103 FP32
model tensors and one legacy int64 position buffer with shape [1,512] and
values 0 through 511. Actual model count is 22,713,216 parameters, including
147,840 BERT pooler parameters. The BERT pooler does not feed the last hidden
state used for these vectors. The model has 6 layers, 12 heads, hidden width
384, intermediate width 1,536, 512 position embeddings and 30,522 IDs.
The 256-position inspection policy puts at most 254 content IDs between the
input markers 101 and 102 for every stretch.

An authored control `Hello, café!` was normalised to `hello, cafe!`. The
actual pieces are `[CLS]`, `hello`, `,`, `cafe`, `!`, `[SEP]`; their IDs are
`[101,7592,1010,7668,999,102]`. The normalised pre-tokeniser spans are
`(0,5),(5,6),(7,11),(11,12)` before adding markers. Empty and whitespace
inputs both went through `[101,102]` and produced finite unit vectors.
For the authored surrogate-boundary fixture, 50,000 units were retained,
two were omitted, and the only final IDs were the two markers.

Six actual FP32 inference inputs were finite with 384-dimensional output
and vector L2 norms between 0.99999994 and 1.0. The largest content control
had 509 IDs split into [254,254,1]. The 256-position selected forward had a
[256,256] head matrix, one returned 256-entry row with sum 1.00000033 and
seven hidden stages of shape [256,384]. The short CLI trace JSON was
572 bytes. Independent replay of the worker's FP32 accumulator and
float64 norm *on the same BERT hidden vectors* differed by at most
7.450580596923828e-08 per final coordinate across the six controls, within
the 5e-7 inference-arithmetic tolerance. This comparison held weights,
hidden vectors and IDs fixed. The ONNX graph, actual Outpost worker vectors
and export are Phase 4D work.

Single-process measured load was 0.09752 s wall and 0.09750 s CPU. The short
selected trace took 4.85 ms wall and 4.85 ms CPU. The three-stretch selected
trace took 59.44 ms wall and 65.77 ms CPU. The process reached 581,877,760 peak
RSS bytes (macOS process readout, about 555 MiB) and ran for 2.01 s including
dependencies, model and additional forward passes for the independent pooling
check. These are single-run timings on this host.

## Reproduction and gates

With the known optional dependency cache:

```sh
cd /Users/tylerallen/Documents/projects/outpost-model-/examples/embeddings/minilm
UV_CACHE_DIR=/private/tmp/modellab-minilm-reader-tools-cache uv lock --check --offline
UV_CACHE_DIR=/private/tmp/modellab-minilm-reader-tools-cache UV_PROJECT_ENVIRONMENT=/private/tmp/modellab-minilm-reader-env uv sync --locked --offline
UV_CACHE_DIR=/private/tmp/modellab-minilm-reader-tools-cache UV_PROJECT_ENVIRONMENT=/private/tmp/modellab-minilm-reader-env uv run --locked --offline pytest -q
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb /bin/sh /private/tmp/modellab-minilm-reader-offline-run.sh
```

The exact standard-tools source lock was the starter for the independent
project lock. Its already exact hashes and package versions were retained,
the explicit safetensors version and project name were recorded, and the
three unused PEFT-related packages were removed. Both `uv lock --check
--offline` and a completely fresh `uv sync --locked --offline` accepted it. The
default gate passed 30 with 12 opt-in real checks skipped. The first focused
red run recorded missing behaviour at 25 failed and nine errors. A subsequent
real red run exposed the two tokenizer implementation differences and the
missing token-piece field. One initial OS-denied test pass exposed read-only
copy permissions in the mutation fixture. The test now changes only its
disposable copy's permissions before corrupting it.

The original OS-denied suite passed **42 tests** in 2.18 s with all opt-in inputs.
A fresh profile configured `(deny network*)`; the outbound IPv4 control
failed immediately with EPERM and the disposable HF cache was still empty
after import, independent verifies/inspection, measurement and tests. Test
evidence is `/private/tmp/modellab-minilm-reader-offline.log`. Fresh command
outputs and the published model remain under
`/private/tmp/modellab-minilm-reader-offline.sAf9fQck`. The measured six-case
profile is `actual.json` SHA-256
`765cd44472df655070bc704f3bd2e2615053bab0b86dbfbacf6e5e28de49aca6`. The
CLI verify and inspect receipts are `verify.json`
`e469c80cfef873153d8b2f798f527e32b8069e010fa9677b7e517f0d546801fa` and
`inspect.json`
`cc55ca535241307350d735262fc246ba274086ccbebad24546e1f288d1d2dd53`.
Only disposable authored values were inspected. The reader gates were
executed here; the controller owns the independent review and applicable
parent branch gates. Linux packages are locked with the standard-tools CPU
index precedent; this execution was on macOS. No live or sibling Outpost
process, data or model store was executed or changed. No corpus preparation,
training, subprocess protocol, server, web, ONNX or export was implemented
in this reader increment.

## Original frozen reader paths

All paths are under `examples/embeddings/minilm/`.

| Path | SHA-256 |
| --- | --- |
| `README.md` | `79365a4c22f3af6d21b790517144e1607edf26a11f7d1b4e31123b64c3976385` |
| `assets.py` | `62c92413ffbe03c627792d94d53b482886298869b90c3df3b8d7e22a4afd3e4c` |
| `minilm.py` | `50597199f958a61360860b48570d6ec9671ab526bf3f10bcbe4c95aa1bbdc057` |
| `pyproject.toml` | `7974636f36456c08592c53adda86b0984e4ccaf89c84326b1e4a1432a6ece61d` |
| `reader.py` | `ab0369c48a866d7fedea27f1cf9730ff89fc866ffcfa26df61806fd7b3ace963` |
| `tests/test_assets.py` | `af29df7c7e0b95ad653d148d0f3ab59e759a734b5ca36efcdce8c073c1e84e20` |
| `tests/test_reader.py` | `3c3b80e7879061ea22dee0aba0d1e97252f5a8652952fea4c08df1eae31e12af` |
| `tests/tokeniser_reference.mjs` | `1ac744efbaefcd0fb68497a2e0b3703e24093fb6d68423aa81204aa30d4ffe8a` |
| `uv.lock` | `7d75b847d26684c5bfb140b811b896347add0e7edc1d44a09fc0953ba7395386` |

## Correction round 1

Source base `aea19cc769d5d9d623789bff8bf64891ce31da7e`. The verified
`forward_pool` helper disables ambient CPU autocast for the model forward
and masked pooling. This keeps real FP32 inference and gradients when a
caller has enabled CPU BF16 autocast. The helper preserves autograd and
restores the caller's autocast state. Its signature, the string reader APIs,
the policy name and the trace's selected-row bounds are unchanged.

The terminal `inspect` path now strictly decodes stdin as UTF-8 in reads of
at most 65,536 bytes. It counts UTF-16 units through EOF, keeps only 100,000
UTF-16 bytes before conversion back to a scalar string, and updates the
reported omitted units from the full stream. A cut through an astral pair
preserves one UTF-16 unit at the cap and counts the other as omitted.
Malformed and incomplete UTF-8, including beyond the retained prefix,
return exit code 1 and the message
`Inspect expects valid UTF-8 input on stdin.` without output JSON.
The command still reads the complete valid stream, with time proportional
to input length. The CLI stream buffer is separate from the bounded model
trace and from the public in-memory string API.

The verified JS control inventory is 22 authored rows, with equality on
20 and the same two explicitly asserted Unicode divergences. Full
30,522-entry vocabulary equality remains verified. The historical
denominator in this report has been corrected.

### Exact verification

The first focused command ran against the original reader code after adding
the five behavioural tests. The focused command was then repeated with both
corrections.

```sh
cd /Users/tylerallen/Documents/projects/outpost-model-/examples/embeddings/minilm
MODELLAB_MINILM_TEST_ASSETS=/private/tmp/modellab-minilm-reader-assets/source /private/tmp/modellab-minilm-reader-env/bin/python -m pytest -q -k 'ambient_cpu_autocast or differentiable_update_inside_autocast or cli_stdin'
MODELLAB_MINILM_TEST_ASSETS=/private/tmp/modellab-minilm-reader-assets/source /private/tmp/modellab-minilm-reader-env/bin/python -m pytest -q -k autocast
UV_CACHE_DIR=/private/tmp/modellab-minilm-reader-tools-cache UV_PROJECT_ENVIRONMENT=/private/tmp/modellab-minilm-reader-env uv run --locked --offline pytest -q
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb /bin/sh /private/tmp/modellab-minilm-reader-round1/offline-run.sh
```

- `/private/tmp/modellab-minilm-reader-round1/red.log` records **5 failed,
  42 deselected in 2.88 s** before the fixes. The real pin under autocast
  reproduced the vector and trace drift. The real gradient diverged across
  all 384 elements of the selected output bias, with max delta
  0.00019128620624542236. The three CLI cases rejected the original
  unbounded read request of `-1`.
- `autocast-green.log` records **2 passed, 45 deselected in 1.92 s** with
  the FP32 fix alone. Selected attention and hidden-coordinate values and
  final vectors are exactly equal with and without outer BF16 autocast.
  The matching finite nonzero FP32 gradient produced a real SGD change to
  the selected encoder output bias in the test. The original weight was
  restored before reuse.
- `focused-green.log` records **5 passed, 42 deselected in 2.24 s** after
  both changes. The CLI fixture forces a two-byte accented letter and a
  four-byte emoji across byte-read boundaries. It retains 50,000 UTF-16
  units, omits four, preserves the expected accent-stripped IDs and consumes
  the valid suffix. The malformed surrogate encoding and incomplete
  four-byte sequence after the retained prefix both fail cleanly.
- `default.log` records **30 passed, 17 skipped in 1.88 s**. Skips are the
  opt-in actual pinned-model and JS reference checks when no data is supplied.
- `offline.log` records **47 passed in 2.55 s** with all real opt-in files,
  OS-denied networking and a fresh import and empty HF cache. The network
  control failed with `EPERM` as designed. The script separately ran
  actual CLI import, verified load, inspect and the six-case arithmetic
  measurement before pytest. The verified architecture and short CLI
  output are byte-identical to the original run. The final six-case maximum
  arithmetic delta remains 7.450580596923828e-08.

The real network-denied rerun is
`/private/tmp/modellab-minilm-reader-round1/offline.KhlIe1jc`.
Its `actual.json` SHA-256 is
`72649d129b71d29088ea87d010971fb5864ecbe128f1c9f8b6a696e5c16bd66d`.
Original implementation was independently rerun by the controller at
`/private/tmp/modellab-minilm-reader-offline.SW1JoVc6` with 42 passing, in
`/private/tmp/modellab-minilm-reader-controller-offline.log`. The correction
did not alter the pins, package lock, asset receipts, trainer, worker,
server or UI. Execution evidence remains Apple Silicon macOS.

### Correction freeze

All paths are under `examples/embeddings/minilm/`. The fix-only diff
compares exact copies of the original nine frozen files with their current
copies. Only the four paths shown by the diff changed.

| Path | SHA-256 |
| --- | --- |
| `README.md` | `4e786dfa41c3d2da91b237b55e8b4ed86c2709790185e83d44c9d43d3af99637` |
| `assets.py` | `62c92413ffbe03c627792d94d53b482886298869b90c3df3b8d7e22a4afd3e4c` |
| `minilm.py` | `46d71f299960b18baa0c53ec54e6cf27398301849f41e8954429edf223a61802` |
| `pyproject.toml` | `7974636f36456c08592c53adda86b0984e4ccaf89c84326b1e4a1432a6ece61d` |
| `reader.py` | `8d70a59fdb7f75db633acdf8ea38013c6b6921fad732126dce91569989c0ebce` |
| `tests/test_assets.py` | `af29df7c7e0b95ad653d148d0f3ab59e759a734b5ca36efcdce8c073c1e84e20` |
| `tests/test_reader.py` | `d5da162a4907f4cf94933a65d299755204d317aa5d0afd8d074d6ee88dc1aa19` |
| `tests/tokeniser_reference.mjs` | `1ac744efbaefcd0fb68497a2e0b3703e24093fb6d68423aa81204aa30d4ffe8a` |
| `uv.lock` | `7d75b847d26684c5bfb140b811b896347add0e7edc1d44a09fc0953ba7395386` |

The diff is also available at
`/private/tmp/modellab-embedding-minilm-reader-round1.diff`, SHA-256
`f079cc3bf17ce7ce96d1d9c64b519cfbb3ee2cf7b70dc922cc7be104ed326b00`.

```diff
diff -ru original/README.md fixed/README.md
--- original/README.md	2026-11-30 22:11:13
+++ fixed/README.md	2026-11-30 22:12:42
@@ -23,8 +23,10 @@
 
 The optional trace arguments select a stretch, layer, head, position and
 hidden coordinate, all from zero. The JSON reports one attention row and
-one hidden coordinate at each stage. Model loading and inspection use the
-specified local files. The inspection policy records FP32 eager inference
+one hidden coordinate at each stage. The command checks the full UTF-8
+stream and retains only the first 50,000 UTF-16 units. The JSON counts the
+units that were left out. Model loading and inspection use the specified
+local files. The inspection policy records FP32 eager inference
 and the original Rust-backed WordPiece tokeniser. The JavaScript reference
 has the same vocabulary and can make different decisions on some Unicode
 text.
diff -ru original/minilm.py fixed/minilm.py
--- original/minilm.py	2026-11-30 22:11:13
+++ fixed/minilm.py	2026-11-30 22:12:42
@@ -1,10 +1,12 @@
 """Import, verify and inspect a pinned MiniLM on the local CPU."""
 
 import argparse
+import codecs
 import json
 import sys
-from dataclasses import fields, is_dataclass
+from dataclasses import fields, is_dataclass, replace
 from pathlib import Path
+from typing import BinaryIO
 
 from assets import import_base
 
@@ -26,6 +28,23 @@
     return threads
 
 
+def _read_stdin(stream: BinaryIO, limit: int) -> tuple[str, int]:
+    """Read strict UTF-8 in chunks and keep only the model's UTF-16 prefix."""
+    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
+    prefix = bytearray()
+    total_bytes = 0
+    try:
+        while chunk := stream.read(65_536):
+            utf16 = decoder.decode(chunk).encode("utf-16-le")
+            total_bytes += len(utf16)
+            prefix.extend(utf16[:2 * limit - len(prefix)])
+        decoder.decode(b"", final=True)
+    except UnicodeDecodeError:
+        raise ValueError("Inspect expects valid UTF-8 input on stdin.") from None
+    omitted = (total_bytes - len(prefix)) // 2
+    return prefix.decode("utf-16-le", errors="replace"), omitted
+
+
 def main() -> int:
     parser = argparse.ArgumentParser(description=__doc__)
     commands = parser.add_subparsers(dest="command", required=True)
@@ -47,15 +66,17 @@
         if args.command == "import":
             result = {"model": str(import_base(args.source, args.store))}
         else:
-            from reader import TraceSelection, load_base, torch
+            from reader import MAX_UTF16_UNITS, TraceSelection, load_base, torch
 
             torch.set_num_threads(args.threads)
             model = load_base(args.model)
             result = {"assets": model.receipt, "architecture": model.architecture, "cpu_threads": torch.get_num_threads()}
             if args.command == "inspect":
-                text = sys.stdin.buffer.read().decode("utf-8")
+                prefix, omitted = _read_stdin(sys.stdin.buffer, MAX_UTF16_UNITS)
                 selection = TraceSelection(*args.trace) if args.trace is not None else None
-                result["embedding"] = model.embed(text, trace=selection)
+                embedding = model.embed(prefix, trace=selection)
+                encoding = replace(embedding.encoding, omitted_utf16_units=omitted)
+                result["embedding"] = replace(embedding, encoding=encoding)
         print(json.dumps(result, default=_json_value, ensure_ascii=True, allow_nan=False))
     except (ValueError, OSError) as error:
         print(error, file=sys.stderr)
diff -ru original/reader.py fixed/reader.py
--- original/reader.py	2026-11-30 22:11:13
+++ fixed/reader.py	2026-11-30 22:12:42
@@ -272,16 +272,17 @@
 
 
 def forward_pool(model: BertModel, batch: Batch, *, trace: bool = False):
-    """Return the differentiable pooling tensors and original BERT output."""
-    output = model(
-        input_ids=batch.input_ids,
-        attention_mask=batch.attention_mask,
-        token_type_ids=batch.token_type_ids,
-        output_attentions=trace,
-        output_hidden_states=trace,
-        return_dict=True,
-    )
-    return masked_mean_unit(output.last_hidden_state, batch.attention_mask), output
+    """Return the differentiable FP32 pooling tensors and original BERT output."""
+    with torch.autocast(device_type="cpu", enabled=False):
+        output = model(
+            input_ids=batch.input_ids,
+            attention_mask=batch.attention_mask,
+            token_type_ids=batch.token_type_ids,
+            output_attentions=trace,
+            output_hidden_states=trace,
+            return_dict=True,
+        )
+        return masked_mean_unit(output.last_hidden_state, batch.attention_mask), output
 
 
 class MiniLM:
diff -ru original/tests/test_reader.py fixed/tests/test_reader.py
--- original/tests/test_reader.py	2026-11-30 22:11:13
+++ fixed/tests/test_reader.py	2026-11-30 22:12:42
@@ -222,3 +222,93 @@
         weights["embeddings.position_ids"][0, 1] = 0
     with pytest.raises(AssetError, match="tensors|shape|dtype"):
         checked_weights(weights, expected, 4)
+
+
+def test_real_fp32_vector_and_trace_survive_ambient_cpu_autocast(real_model):
+    from reader import TraceSelection
+
+    text = "Cold water freezes near zero degrees."
+    selection = TraceSelection(stretch=0, layer=5, head=11, position=2, coordinate=383)
+    normal = real_model.embed(text, trace=selection)
+    with torch.autocast("cpu", dtype=torch.bfloat16):
+        ambient = real_model.embed(text, trace=selection)
+        assert torch.is_autocast_enabled("cpu")
+
+    assert ambient.policy == normal.policy
+    assert (
+        (ambient.final.vector - normal.final.vector).abs().max().item(),
+        max(abs(a - b) for a, b in zip(ambient.trace.attention_row, normal.trace.attention_row, strict=True)),
+        max(abs(a - b) for a, b in zip(ambient.trace.hidden_coordinates, normal.trace.hidden_coordinates, strict=True)),
+    ) == (0.0, 0.0, 0.0)
+
+
+def test_real_fp32_pooled_forward_preserves_a_differentiable_update_inside_autocast(real_model):
+    from reader import forward_pool, make_batch
+
+    batch = make_batch(real_model.tokenise("Cold water freezes near zero degrees.").stretches)
+    weight = real_model.model.encoder.layer[-1].output.dense.bias
+    before = weight.detach().clone()
+    optimiser = torch.optim.SGD([weight], lr=0.01)
+    pooled, _ = forward_pool(real_model.model, batch)
+    expected = torch.autograd.grad(pooled.vector[0, 0], weight)[0]
+    with torch.autocast("cpu", dtype=torch.bfloat16):
+        pooled, _ = forward_pool(real_model.model, batch)
+    actual = torch.autograd.grad(pooled.vector[0, 0], weight)[0]
+    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
+    assert actual.dtype == torch.float32
+    assert torch.isfinite(actual).all() and actual.abs().sum() > 0
+
+    try:
+        weight.grad = actual
+        optimiser.step()
+        assert not torch.equal(weight, before)
+    finally:
+        optimiser.zero_grad(set_to_none=True)
+        with torch.no_grad():
+            weight.copy_(before)
+
+
+class ChunkedStdin:
+    def __init__(self, payload: bytes):
+        import io
+
+        self.buffer = self
+        self.stream = io.BytesIO(payload)
+
+    def read(self, size=-1):
+        assert 0 < size <= 65_536, "inspect must use bounded stdin reads"
+        # Force a two-byte é and a four-byte emoji across separate reads.
+        return self.stream.read(min(size, 4 if self.stream.tell() == 0 else 3))
+
+
+def test_cli_stdin_preserves_multibyte_text_and_split_surrogate_counts(real_assets, monkeypatch, capsys):
+    import sys
+
+    from minilm import main
+
+    prefix = "café" + " " * 49_995
+    source = prefix + "😀Z𠀀"
+    stream = ChunkedStdin(source.encode("utf-8"))
+    monkeypatch.setattr(sys, "stdin", stream)
+    monkeypatch.setattr(sys, "argv", ["minilm.py", "inspect", str(real_assets)])
+    assert main() == 0
+    result = json.loads(capsys.readouterr().out)["embedding"]["encoding"]
+    assert result["ids"] == [101, 7668, 102]
+    assert result["pieces"] == ["[CLS]", "cafe", "[SEP]"]
+    assert result["retained_utf16_units"] == 50_000
+    assert result["omitted_utf16_units"] == 4
+    assert stream.stream.tell() == len(source.encode("utf-8"))
+
+
+@pytest.mark.parametrize("tail", [b"\xf0\x9f", b"\xed\xa0\x80"])
+def test_cli_stdin_rejects_invalid_utf8_even_after_the_prefix(real_assets, monkeypatch, capsys, tail):
+    import sys
+
+    from minilm import main
+
+    monkeypatch.setattr(sys, "stdin", ChunkedStdin(b" " * 50_000 + tail))
+    monkeypatch.setattr(sys, "argv", ["minilm.py", "inspect", str(real_assets)])
+    assert main() == 1
+    response = capsys.readouterr()
+    assert not response.out
+    assert response.err == "Inspect expects valid UTF-8 input on stdin.\n"
```
