# Independent review of the actual MiniLM ONNX export

Root reviewed the 30-path candidate at patch SHA-256
`6da91581d27f90bad949382713b4d9ef40e4a455f03567e7f1125543b90b52e8`
over `3e11678`. Every result hash matched its frozen manifest. Integration
changed only overlapping README/glossary text, then clarified the read-only
loading message and ONNX-versus-PyTorch matrix storage orientation.

The review covered actual graph export and shape/operator checks, the fixed
47-input comparison, the same-worker-ID PyTorch reconstruction, the unchanged
worker and separate diagnostic, pinned runtime staging, command deadlines,
process reaping and retained host reservation, exclusive publication and exact
saved report readback. No Outpost mutation is part of this implementation.
The first failed q8 recipe and separately declared passing recipe remain
separate records; numerical conversion fidelity is not retrieval quality.

Two findings were corrected before the reviewed freeze. Native graph-check
bytes are now members of the content-identified candidate, checked on reopening.
The UI and API have an explicit reuse-only read, which neither requires the
optional export tools nor starts computation when a report is missing.
The ordinary app test covers both changed native-check bytes and a missing
worker evidence file, as well as reopening with tools unavailable.

Root independently reran the real ordinary training/export API on the combined
source using already installed pinned tools and disposable data. It passed in
67.17 seconds. The generated per-channel candidate passed all 47 numerical
controls with minimum cosine 0.9826562887992689. The separate training ranking
observation remained 21 of 22 before and after the small update, with one rank
improvement and 21 unchanged ranks; this is not evidence of improved success
rate. Actual browser and full repository integration gates are recorded by the
release ledger, separately from this scoped review.

The tested export runner is macOS arm64 with the documented pinned Python,
Node/WASM closure and OS network denial. Other platforms are unavailable rather
than silently accepted. The fixed public development controls and ranking
inventory are not a substitute for the subsequent held-back hybrid evaluation.
