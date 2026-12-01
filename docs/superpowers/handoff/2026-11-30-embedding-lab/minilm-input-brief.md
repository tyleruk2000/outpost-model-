# MiniLM adaptation A1: preserve the exact training evidence

Implement only A1 in `docs/superpowers/plans/2026-11-30-minilm-adaptation.md`.
The verified reader at `5a21207` and scratch corpus/eligibility contracts are
reviewed. Keep the full adaptation defaults, optimiser, checkpoint/export,
RunStore bridge and UI for their later increments. No claim of completed
pretrained adaptation from preparation alone.

Own `server/modellab/embeddings/minilm_inputs.py`,
`server/tests/test_minilm_inputs.py`, the new `minilm-input` command in
`examples/embeddings/prepare.py`, optional
`examples/embeddings/minilm/inputs.py` and `tests/test_inputs.py`. The existing
private split-evidence helper may become public for shared use with unchanged
scratch behaviour; name that supporting diff in the report. Do not add core
packages to the optional project's lock or import FastAPI/Pydantic there.
Read the plan's exact projection and tokenised-manifest schemas before coding.

The core resolves and verifies an immutable PairBundle, applies the existing
eligibility rules, and exports canonical source and selection bytes into a
fresh explicit private destination. The optional reader validates bounded
types, IDs, references and byte identity and tokenises using the verified
MiniLM reader. The parent is the eligibility authority: a self-consistent
digest does not prove that arbitrary third-party labels were approved.

Preserve every permitted positive. If any permitted positive is empty or
overlength, exclude the whole training question. Unusable reviewed negatives
remove only their edge; a question must retain at least one. Record the real
exclusion reasons/counts and original selection identity. All training inputs
fit one 1–254-content-token stretch, with no omitted input. Literal marker
text and Unicode follow the reader's actual tokeniser policy. Keep final
questions out of the training/evaluation selection; the full canonical source
bundle remains retained for later verification.

Use synthetic fixtures for malformed/overlength/grade-boundary tests, then
prepare both the authored corpus and the previously verified pinned Outpost
documentation corpus using the actual offline MiniLM tokeniser. Verify
deterministic IDs, unchanged exported identity on reread, real retained counts
and exclusions, private confirmation and refusal of existing/changed/linked
publication paths. Preserve original notices and do not read owner data or
modify/execute sibling or live Outpost. Existing approved assets and the
separate locked environment are recorded in the reader report and plan.

Run the focused core and optional input/reader checks with explicit current
`PYTHONPATH` for the core, and the actual locked optional interpreter. The
optional parser must work without importing the core. No server/UI changes,
no training jobs, no downloads unless a recorded prerequisite is genuinely
missing, no commits and no subagents. Return a reusable API summary, observed
actual counts, exact hashes/diff and a temporary implementation report for
independent review. Later training builds only on its reviewed contract.
