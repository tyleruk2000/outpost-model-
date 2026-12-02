# Deeper RAG and vector search implementation plan

> **For agentic workers:** Use superpowers:executing-plans and superpowers:test-driven-development. The owner authorised concurrent subsystem work in the current checkout. The coordinating agent integrates and commits.

**Goal:** Compare three local retrieval methods against identical saved inputs, then inspect the source, encoder, score and downstream answer independently.

**Architecture:** Expand the existing immutable Knowledge search receipt additively. A dedicated subprocess uses the reviewed MiniLM reader in its own pinned interpreter. The existing React Knowledge stages consume saved search evidence, including a read-only three-receipt comparison and held-back relevance review.

**Tech stack:** Python, Pydantic, NumPy SVD, the existing standalone MiniLM environment, React, TypeScript and SVG.

**Spec:** [Connected teaching batch, part 3](../specs/2026-12-02-connected-teaching-batch-design.md#3-deeper-rag-and-vector-search)

## Global constraints

- All three methods compare the same snapshot ID and digest, exact question and top-k. They use stable chunk IDs. Answer model settings are independent.
- No network on page load, no server dependency changes, no training in retrieval. Operators can explicitly set up the pinned isolated runtime and Apache-2.0 files.
- MiniLM admits at most 512 passages, 2,048 total stretches including the question, 256 IDs per stretch, 32 rows per forward, and a 180-second job. Preflight a conservative 32 MiB evidence bound before weight loading. An empty input has no rank.
- Retain established receipt bytes and digests. The existing store, public/private flags, cancellation and atomic publication still apply.
- Use scoped table scrolling, keyboard controls and token styling. No new chart dependency.

## Review focus

- Valid-looking input exceeding stretch or output budget must fail before weights are constructed. Parent rejects malformed and overlarge worker response.
- Stop while worker is running must kill and reap it and leave no receipt. Unavailable runtime or wrong files must give actionable messages.
- Degenerate passage rank leaves missing axes; the question only projects onto the passage-fitted basis.
- Saved rank ties and negative cosine stay inspectable. Older receipt bytes are stable through load/save.
- Mismatched question, snapshot or top-k must never appear as controlled comparison. Unjudged selections stay unknown.

## Tasks

### 1. Verified local MiniLM search

- [x] Write server tests in `server/tests/test_knowledge_minilm.py` for an explicit unavailable runtime, immutable historical receipts, trusted-child cancellation and the real pinned fixture using disposable data. Run with `cd server && uv run pytest -n 0 tests/test_knowledge_minilm.py` and confirm failures show the missing retrieval method or worker.
- [x] Add `MiniLMSelection`, versioned identity/encoding and receipt evidence to `server/modellab/knowledge/minilm_types.py` and `retrieval_types.py`. Historical records omit new optional fields. The existing `POST /api/knowledge/search` accepts `{kind:"base_minilm"}`; `GET /api/knowledge/minilm/setup` returns source, licence, exact pin bytes, runtime/asset presence and setup instructions without model loading.
- [x] Add `minilm_process.py` and `minilm_worker.py` under Knowledge. The child uses verified assets and the existing reader functions. Read/check counted token input, preflight budgets, then initialise weights once and keep actual token/mask/mean/norm/384-coordinate results. Scope the interpreter, local asset path and environment to operator configuration. Bound the protocol and reap the child on all exits. Finish typed cosine scoring, deterministic ties and phase timings in the parent.
- [x] Re-run the focused tests, the legacy knowledge tests and the real pinned probe. Report bytes and independent numerical checks.

### 2. Two and three axes from the same PCA fit

- [x] Add projection tests to `server/tests/test_knowledge_projection.py` for a rank-three fixture and rank-two/one behavior. Run focused tests and confirm the extra evidence is missing.
- [x] Factor the existing PCA fit into one function returning the compatible 2D result and optional 3-axis evidence. Use one SVD on the valid passage matrix, canonical signs, and project the question separately. Include explained variance and retain rank-deficient axes explicitly unavailable.
- [x] Add a browser-safe rotatable/zoomable SVG mode in existing `Projection.tsx`. Retain keyboard passage selection and paginated numerical coordinates. Tests cover 2D/3D switch and unavailable third axis.

### 3. Controlled comparison and teaching

- [x] Add Vitest coverage for three compatible saved search receipts, stale/mismatched controls, graded/unknown judgements, and MiniLM setup and evidence. Confirm a red result before changing the components.
- [x] Extend `Retrieval.tsx`, `KnowledgeScreen.tsx`, `RetrievalEvidence.tsx`, `History.tsx` and a focused comparison component. Select one saved receipt per method, confirm exact inputs and align ranks by stable chunk ID. The explicit review grades passages while the ranks are concealed. Evaluate only authored grades and show unknowns, known relevant count and known relevant retrieved among top-k. Retain review in tab memory.
- [x] Show what each stage receives and produces, progress/timing availability, full-space coordinate arithmetic, separate embedding spaces and passage-to-context links. Add manual held-back/changed-note instructions and fixture notes in the guide. Provide runnable local setup and test instructions.
- [x] Run Vitest/typecheck and hand over desktop/mobile browser and full-suite checks to the coordinating agent. Record facts, boundaries, fixture evidence and any decisions in the handoff.
