# Ordinary CPU continuation review

Root reviewed the implementation independently of bounded_run_metadata. Scope:
the new native save receipt, shared CPU generator validation, ordinary restore,
exact reader/capture, conservative disk reservation, tests and related teaching.

The versioned state is per-file and captured from the actual model device.
CPU dropout uses its own recorded byte state alongside the batch generator.
Malformed declared records are refused before destructive history rewind;
legacy absence preserves the previous continuation behaviour without inventing
historical state. Initial/guided/Tiny schemas retain their existing paths.
Snapshots do not acquire optimiser or RNG state. Exact inspection checks the
original device and uses the bounded shared reader in host and child.

The native regression compares actual next X/Y, logits, loss, AdamW state and
later weights against uninterrupted training for random windows and an epoch
rollover. Named/archive cases compare an isolated capture with actual Continue,
including offline refusal and restore. Simulated low-disk/quotas leave the prior
save intact. The old unsupported fixture deliberately removes both new fields,
so it tests a legacy file rather than redefining the new behaviour as legacy.
Shared-process RNG isolation and no replay mutation remain checked.

No blocking finding. CPU equality is scoped to a compatible CPU runtime, not
accelerator continuation. Conservative queued space may reserve the receipt
twice for an already-modern save; this bounded extra reserve avoids decoding a
checkpoint merely to estimate space. One step's separate fresh-stream example
is now described accurately and links to the exact training debugger.

Implementer evidence: 343 focused functional tests passed, three skipped; a
separate documentation check found missing docstrings in concurrent tokeniser
work and was sent to that owner. 34 focused One step/Guide tests and the real
mature-save Chromium debugger passed. Final integrated gates are still required
before release; this review is not a claim that those gates have already run.
