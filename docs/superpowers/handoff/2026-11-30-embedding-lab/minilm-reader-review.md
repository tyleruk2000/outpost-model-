# Independent MiniLM reader review

**Verdict: changes requested.** The verified local import and actual model
acceptance ran successfully. The reusable reader can emit mixed-precision
results under its FP32 policy label.

## Revision and checked evidence

- Main was at `aea19cc`. The nine untracked reader paths are the exact nine
  listed in the implementation report. All nine frozen SHA-256 values and
  all three recorded output hashes matched. No repository files were changed
  in this review.
- The prerequisite asset ledger and the code agree on both revisions, the
  eleven base files and their identities, and the two Xenova JSON identities.
  A fresh CLI import into a disposable store and a separate CLI verify loaded
  the actual 91,578,415-byte pinned model. The weights match raw SHA-256
  `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`.
  The verify entry point reported 22,713,216 parameters including 147,840
  pooler parameters, CPU float32 weights, eager attention, 6 layers, 12
  heads, 384 width and 256 positions per reader stretch.
- `uv lock --check --offline` resolved the 31 locked packages. A fresh
  `python -m pytest -q -p no:cacheprovider --basetemp <disposable>/pytest`
  with the new imported model, the verified Xenova assets and the verified
  Node module passed all 42 focused tests in 2.35 s. The managed shell returned
  EPERM on an independent outbound IPv4 connect check and the new HF cache
  remained empty. The managed shell refused a nested macOS denial profile,
  so this independent run used the existing managed restriction. The
  implementer's matching log and the controller's separate run report
  42 passing under their explicit macOS denial profile.
- Descriptor-based reads compare pinned exact-size bytes before model loading.
  Construction takes verified bytes through the concrete BERT and Tokenizers
  APIs directly. Source links, hard links, extra entries, malformed files and
  pre-existing stores are covered by the focused tests. The empty destination
  test passed, as did the separate real import. The reader has no alternative
  weight format, automatic configuration selection or Hub lookup.
- The default FP32 path uses real unpadded selected eager forwards and reports
  the actual embeddings, hidden coordinates and attention row. A separate
  256-position probe gave a 6,313-byte trace, with head shape 256×256 and
  hidden-stage shape 7×256×384. The probe rejected boolean stretch indices,
  negative layers, head 12, a position beyond the selected stretch and
  coordinate 384. Tests used real empty/special-token paths, padding masks
  and 253/254/255/509 content-token boundaries. The actual receipt records
  finite vectors, measured timings and the same-hidden-state arithmetic
  comparison. Its scope is accurately distinct from worker ONNX vectors.

## Findings

### P2 — Ambient CPU autocast changes the result under the FP32 policy label

`examples/embeddings/minilm/reader.py:274` and `:341`.

Load the verified model and call its public reader on the same text inside
and outside a CPU autocast context.

```python
import torch
from reader import TraceSelection, load_base

torch.set_num_threads(1)
model = load_base(pinned_model_path)
text = "Cold water freezes near zero degrees."
selection = TraceSelection(0, 5, 11, 2, 383)
normal = model.embed(text, trace=selection)
with torch.autocast("cpu", dtype=torch.bfloat16):
    ambient = model.embed(text, trace=selection)
print(ambient.policy, (normal.final.vector - ambient.final.vector).abs().max().item())
print(max(abs(a-b) for a, b in zip(normal.trace.attention_row, ambient.trace.attention_row)))
```

On the actual pin both outputs had float32 vectors and the same
`fp32-eager-rust-wordpiece-stretches-v1` label. The final coordinate delta
was 0.0007851471 and the maximum attention delta was 0.0007653087.
The normal CLI has no ambient autocast. The reusable API inherits the
caller's autocast, and a final float32 tensor cannot establish the precision
of the preceding matrix products. Disable CPU autocast for the explicitly
FP32 forward, or refuse the active mode clearly. Exercise the context against
the real pinned model and check vector and trace results.

### Evidence correction — 20 of 22 JavaScript controls matched

`examples/embeddings/minilm/tests/test_reader.py:161` enumerates 22 controls.
The test passed and asserts exactly two differences, for Greek final sigma and
supplementary CJK. Update the temporary report's 19 of 21 to 20 of 22. The
vocabulary check covered all 30,522 entries. The two differences and the
separate Rust-backed label are appropriate.

### Follow-up — The standalone operator CLI buffers all input before the prefix limit

`examples/embeddings/minilm/minilm.py:56`.

A disposable stdin wrapper verified that the inspect command requests
`read(-1)` before UTF-8 decoding. The encoding stage bounds tokenisation and
model work to 50,000 UTF-16 units, and the trace bound is independent. A large
piped file still needs memory for its unbounded byte input and decoded text.
If the standalone command is expected to impose a memory bound, read and
validate UTF-8 incrementally, count the full UTF-16 length and retain only the
prefix. Preserve omitted-unit and split-surrogate evidence. The later parent
protocol retains its own separate bounds.

The review excludes training, parent protocol, Outpost worker vectors, live
services and core suites. The independent test store and receipts are at
`/private/tmp/modellab-minilm-reader-review.GSB78jX9`.
