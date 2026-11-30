# Ollama store compatibility review

**Spec compliance — the observed two-tag store is supported. An acceptance-evidence issue remains for an interrupted installation.**

The real download diagnostic records an 858-byte canonical manifest with digest `7df6b6e0…` and a 1,021-byte legacy downgrade anchor with digest `6f76d434…`. A read-only check of the staged native tag confirmed its exact relative link to the canonical blob. The host recognises both pinned representations, checks the anchor's extra layer against the canonical document and verifies the underlying files. It preserves existing tag entries during publication. See `server/modellab/recorder/model_assets.py:71,102,200` and `server/tests/test_recorder_model_assets.py:522,535,571`.

Recovery retains verified staging between the legacy and native publication steps. The focused fixture interrupts publication at the native link and forbids another download during retry. Explicit preparation creates both scan roots for the read-only model mount, including when a matching model uses just one layout. See `server/modellab/recorder/model_assets.py:497,629` and `server/tests/test_recorder_model_assets.py:598,617`.

## Findings

1. **Important — acceptance can certify the downgrade anchor as the model identity.** If publication has installed the exact downgrade anchor and all blobs but has yet to create the native name, the recorder correctly reports an incomplete installation. The independent acceptance preflight falls back to the legacy file, hashes its wrapper bytes and returns that digest as its expected model identity. The real journey then compares runtime evidence against that value. A small offline fixture confirmed the disagreement: recorder state `incomplete`, acceptance layout `manifests`, acceptance digest equal to the wrapper and different from the canonical digest. Reject this interrupted curated state in preflight, keep ordinary raw legacy manifests supported, and cover the state before and after adding the native name. See `scripts/recorder_acceptance/assets.py:233,259` and `scripts/recorder_acceptance/__main__.py:62`.
2. **Minor — an existing tag with a missing canonical blob is described as a missing tag.** The bounded metadata reader can find a recognised native link or downgrade anchor and then raise `FileNotFoundError` when its canonical blob is absent. Status maps this to `missing`, so the screen tells the learner that the tag is absent. A temporary-files check confirmed this for the legacy anchor. Classify the missing dependency as `incomplete` and reserve `missing` for absence of both names. The download action is available today. See `server/modellab/recorder/model_assets.py:117,606` and `web/src/features/recorder/RecorderSetup.tsx:72`.

## Verification

All 23 supplied hashes matched. The implementer reports 171 focused server passes and one opt-in skip, plus 70 web passes and a successful typecheck. The independent checks above used the diagnostic, read-only link inspection and tiny temporary model files. Real UI publication and offline inference remain controller acceptance steps.

**Task quality — needs fixes.** The actual downloaded pair matches the correction. Resolve the acceptance oracle's interrupted-state disagreement before relying on it for evidence that the curated model was installed.
