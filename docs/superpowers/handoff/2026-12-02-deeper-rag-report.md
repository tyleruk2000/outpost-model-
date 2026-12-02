# Deeper RAG and vector search implementation report

Implements part 3 of the approved connected teaching batch in the shared main
checkout. Ready for independent technical review and the coordinating agent's
desktop/mobile browser checks. No owner dataset, Ollama/Outpost deployment,
branch, remote or service was changed by this task.

## Interfaces and behaviour

- In the existing `/knowledge` route, **Local base MiniLM** is a third
  retrieval method. **Check local MiniLM setup** describes the local setup and
  pinned upstream files without importing model packages, checking weight
  contents or opening a connection. **Find passages** is the explicit action
  that starts a standard cancellable Knowledge job. It loads only an operator's
  configured isolated Python environment and pinned local asset folder.
- `GET /api/knowledge/minilm/setup` reports the expected repository revision,
  Apache-2.0 licence, 91,578,415 bytes, default destination, path-presence flags
  and limits. `POST /api/knowledge/search` accepts retrieval
  `{"kind":"base_minilm"}` with the same existing snapshot ID, question,
  top-k and consent fields. Configuration is by `MODELLAB_MINILM_PYTHON` and
  `MODELLAB_MINILM_ASSETS`, or the example virtual environment and imported
  local model directory. No network action is automatic.
- The isolated worker preflights actual checked WordPiece stretches and a
  conservative output estimate before touching model weights, then verifies
  the complete descriptor-checked asset inventory and loads one FP32 CPU
  model for the job. Inference uses up to 32 stretches per forward call.
  Exact duplicate stretch inputs reuse the same measured row within each
  question/passage phase. Stop and deadline terminate and reap the process.
- MiniLM evidence version 1 retains the base files' SHA-256 digests, exact
  tokeniser digest and policy, pieces, real positions and batch masks, actual
  stretch means and norms, and full 384-coordinate final vectors. The parent
  validates the bounded protocol and ranks on full-vector cosine with measured
  norms and stable-ID ties. Empty input carries its actual encoding but no
  score. Comparison and native/Ollama answer model settings stay separate.
- Search receipts keep the original top-level schema. New optional fields are
  omitted when absent, so historical receipt hashes and byte-for-byte reopen
  work. Search evidence now has a 32 MiB cap. MiniLM model verification/loading,
  input preparation, question/passages encoding, scoring, map fit and snapshot
  load have explicit timing fields as applicable. Preparation and generation
  retain their separate jobs and status.
- One PCA fit on valid passage vectors supplies the existing 2D map and up to
  three real axes. Question vectors use the passage centre and axes. The 3D
  SVG uses keyboard-operable rotate/zoom sliders and a coordinate table. A
  missing axis stays unavailable. Each encoder retains its own map.
- The existing saved evidence list accepts three searches for comparison.
  Guards check one receipt per method and the exact snapshot digest,
  question, top-k and passage inventory. The learner grades text before
  revealing the table, which aligns stable IDs, tracks supporting, related
  and unrelated grades, and shows unjudged counts in the inventory and
  selected top-k. Held-back status is attested by the learner. Grades are
  temporary in this open comparison; the underlying receipts are immutable
  and can be opened again. This exercise evaluates one question at a time.
- The bundled Knowledge guide includes deliberate local setup instructions,
  an authored grade exercise with practice and held-back questions, matching
  terminal commands and the existing changed-note experiment. The existing
  CLI adds the optional `--base-minilm` method.

## Verification

- TDD showed unavailable route/method, worker and PCA before implementation,
  the over-budget rejection order while only the pinned tokeniser files
  were present, and missing comparison, setup and map controls.
- `MODELLAB_MINILM_PYTHON=/private/tmp/modellab-minilm-reader-env/bin/python MODELLAB_MINILM_ASSETS=/private/tmp/modellab-minilm-reader-assets/source .venv/bin/python -m pytest -n 0 tests/test_knowledge_minilm.py tests/test_knowledge_projection.py`
  from `server`: 15 passed. The real fixture ran all three methods against the
  same notes, checked a known WordPiece ID sequence, checked 384 coordinates,
  independently computed mean lengths and per-coordinate normalisation,
  checked dot products/cosines, verified deterministic ties and exact
  reopen/export equality. It also checked real blank content and bounded child
  stop/deadline reaping. These tests use a disposable lab data folder.
- The pinned standalone reader's `tests/test_assets.py tests/test_reader.py`
  against the original local asset fixture: 46 passed, one platform-dependent
  check skipped.
- The wider `tests/test_knowledge_*.py tests/test_docs.py` run: 175 passed,
  three existing socket fixtures errored before executing their CLI tests
  because this environment denied the loopback socket bind. The affected tests
  were `test_cli_imports_searches_previews_compares_and_reopens`,
  `test_cli_supplies_both_sources_when_the_notes_disagree` and
  `test_cli_searches_with_the_exact_saved_encoder`. All in-process API, model,
  preservation and docs tests in this scope passed.
- `cd web && pnpm exec vitest run src/features/knowledge`: 20 passed,
  including the read-only three-method join, top-k mismatch, masked MiniLM
  input and coordinate arithmetic, and 3D state/keyboard passage selection.
  JSDOM uses the range change event for the native slider. Real keyboard
  rotation, screenshots, and final production browser checks are for the
  coordinating agent's Playwright gate. The shared typecheck remained blocked by concurrent files outside Knowledge.
  After correcting a test option, no Knowledge errors appeared.
- `git diff --check` passed. Full repository gates and independent review
  remain the coordinating agent's integration checks.

## Integration scope

This changes the Knowledge server and web directories, their tests, the
standalone reader's shared helper functions, the Knowledge CLI and its authored
notes, and the current bundled Knowledge guide. The coordinating agent is
handling shared README screenshots, architecture and glossary integration.
The Knowledge router and navigation already exist. No shared app route has to
be added.

## Independent review

A separate engineer traced the worker, checked the asset and result bounds,
and reviewed passage ranking, projection and the stable-ID comparison.
The review found that the three-way view named methods without exposing their
actual scoring setup. The comparison now includes the pinned scratch run,
step and revision, the base MiniLM revision and policy, and BM25 word policy
and parameters beside the unchanged snapshot and question. The focused
comparison test showed the missing table before the fix and passed both cases
afterwards.

## Real browser verification

With the pinned local interpreter and MiniLM assets configured, both
`knowledge-vectors.spec.ts` cases passed in a disposable Chromium lab. The
new optional scenario trains and pins one scratch encoder, holds the authored
snapshot, question and top-k fixed, then opens actual BM25, scratch and MiniLM
receipts. It checks the MiniLM identity, WordPiece IDs and attention mask,
384-coordinate vector, projected question and passage coordinates. The learner
uses the 3D controls by keyboard, grades one passage, compares rank by stable
ID and reloads the same saved evidence. It checks both themes at 1440 and 390
pixels. Reopening and comparing make no browser POST or outbound request.

Chromium exposed a rotation mismatch. Its 5-degree sliders rounded the old
28/18-degree starting values, while the chart used the unrounded angles.
Initialisation and Reset now use 30/20 degrees, which are on both sliders'
step grids. The test showed a changed position after a keyboard round trip
before the fix, then reproduced the original position on both controls after.

The optional browser test runs with
`MODELLAB_MINILM_PYTHON` and `MODELLAB_MINILM_ASSETS` on the repo Playwright
command. The figure captures are
`docs/screenshots/knowledge-minilm-3d-1440-dark.png` and
`docs/screenshots/knowledge-minilm-3d-390-light.png`. The desktop capture was
rerun with the shell header hidden, then inspected for any machine labels.
