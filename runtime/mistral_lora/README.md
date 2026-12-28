# Mistral adapter runner (Train here, run there, phase 4)

`source-hashes.json` names the runner under `examples/standard_tools/mistral_lora/`, the
round trip `examples/standard_tools/remote_run/roundtrip.py` and `policy.json` (the pinned
model files, the recipe, the memory limits and the authored examples), each with its
SHA-256. A run writes the lock's identity into every saved step's header
(`source_revision`), so a recorded run names the code that made it.

**No acceptance is recorded against this lock yet.** The real training has never run: the
one probe, on the owner's Mac on 28 December 2026 while it was busy with other work, was
stopped by its memory check while the model was loading, before any update
(`docs/superpowers/specs/2026-12-26-train-here-run-there-design.md`, "Phase 4 as built").
The design names the first real run as this lock's first acceptance.

Nothing in the lab checks this lock before running anything: the lab does not start the
runner. A person runs it in a terminal with the commands Train, Run elsewhere shows; it sets
the Hugging Face libraries offline before importing them and is not fenced by the lab's
sandbox. Changing a named file changes the identity: ask the owner first
(`scripts/relock.py`).
