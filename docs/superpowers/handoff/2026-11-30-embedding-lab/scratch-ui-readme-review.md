# Scratch encoder release README check

**Final verdict: pass.** Re-read the corrected README. The Prepare link at line 191 and replay checkbox at lines 217–218 match the UI labels. Line 219 accurately describes the isolation of replay. The roadmap at lines 434–437 distinguishes completed scratch-encoder features from the remaining pretrained and export work. All three findings below are addressed. Both README screenshot files are byte-for-byte identical to the corresponding corrected browser-journey captures.

**Original findings**

1. README.md:191 directs a learner to **Train this corpus**. The actual Prepare link is **Train a scratch encoder** (`web/src/features/embeddings/Bundle.tsx:69`).
2. README.md:217–220 says the original run stays at the replayed step. A learner can replay step 0 of a run already at 24, and a running training job can progress independently. Replay itself leaves the checkpoint and the live run untouched. Comparing two copies requires selecting **Replay a second copy at another temperature** (`web/src/features/embeddings/EncoderReplay.tsx:43–51`).
3. README.md:434–436 still describes encoder training, inspection and measured retrieval comparison as unfinished. The reviewed release supports training and inspecting scratch encoders and comparing ranks across their saved checkpoints. Scope remaining work to pretrained adaptation, cross-model comparisons and Outpost export.

The inspection and ranking captions match the authored browser journey and its saved measurements (`e2e/scratch-encoder.spec.ts:119–135,170–185`). The corpus, scratch-encoder and pretrained-encoder guide links resolve. The scratch-encoder lesson links to the runnable PyTorch workflow and trace-based NumPy checks (`docs/embedding-training.md:295,352`). This review covered documentation and read existing evidence. No suites were rerun.
