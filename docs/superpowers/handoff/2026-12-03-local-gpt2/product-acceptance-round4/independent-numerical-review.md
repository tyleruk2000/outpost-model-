# Round4 partial actual numerical audit

Read-only actual saved-byte audit of `/private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/modellab-gpt2-acceptance-1dckr4m_`, source `28454383ed4525ffee94a8616daccc160547dda69996254dac6bc5a36ada3b67`. Independent script `/private/tmp/audit_gpt2_round4_partial.py`; full tensor hashes/metadata/publication receipts `/private/tmp/gpt2-round4-partial-numerical-audit.json`. No model imports, process jobs, server or model execution by reviewer.

Development uninterrupted `2b51dd18eb53` and resumed `020b7fc61af3`: both finished3, four states0..3 exactly equal in every named raw tensor and metadata field except necessary run ID/lineage. First-update reconstruction covers128 scalars, maximum absolute error1.4953315252697053e-08.

Standard uninterrupted `399f23eeb3bf` and resumed `dffaf530b660`: both finished3, four states0..3 exactly equal in every named raw adapter/optimiser/RNG tensor and numerical/product metadata except run ID/lineage. First-update reconstruction covers **147456 adapter scalars**, maximum absolute error **2.1573156108734004e-09**. Both runs independently satisfy the first-update check. Step0 B tensors are all zero and optimiser tensors absent. Reconstruction uses saved moments/counters, not independently measured gradients.

For all four runs: no pending publication index, all four committed records canonical-revision-valid, whole-file length/SHA256 matches, bounded raw safetensors tensor layouts validated, checkpoint product identity equals immutable run config, numerical sample cursor equals step×4. All actual tensor hashes preserved in JSON.

Both authored original-before/after inventories match each other and current original files, workspace source copies, and each run's owned base byte inventory. Hashing is streamed, no fullsize model allocation. Fixtures remain authored random weights; this is training/state-continuation mechanics evidence, not pretrained language quality or improvement.

Overall acceptance remains incomplete. Standard comparison failed before child launch per root; no standard comparison result or goal40/41-state evidence exists in this audit. Development comparison is present in raw result but its numerical probability/loss output was not independently audited here. This report independently establishes saved-state equality and base preservation, not process/lock/watchdog settlement or the entire HTTP restart chronology. Those remain separate evidence reviews. Failed round and source identity remain unchanged.
