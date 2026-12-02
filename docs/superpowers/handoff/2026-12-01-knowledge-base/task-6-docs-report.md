# Task 6 guide and terminal report

The [Knowledge-base lab guide](../../../knowledge-base-lab.md) follows preparation,
word and vector search, exact prompt preview, generation and citation checks.
It explains the separation between a search encoder and an answer model,
when search alone can answer a question, and how replacing sources or a
model changes an experiment. The PCA section covers the fitted passage
mean and directions, projection of the question in that basis, explained
variance ratios, degenerate maps and the full-coordinate cosine ranking.

The [terminal client](../../../../examples/knowledge_base.py) uses only Python's
standard library. It accepts the selected lab at numeric IPv4 loopback and
disables proxies and redirects. Its subcommands make local note import,
snapshot preparation, word or scratch-encoder search, preview, reviewed-digest
comparison, replay and installed Ollama discovery explicit. The guide records
the privacy acknowledgement, file and terminal output, and follow-up flags.
The two authored Falcon notes cover an update, missing evidence and
disagreement without prescribing what the model must say.

README, architecture and API, glossary, real-world search/RAG/serving and
examples index were updated. Guides includes the lesson and each linked
source, fixture or runtime report. Two existing handoff links that used
line numbers as Markdown heading anchors now point to the relevant headings.

## Independent provider review

Reviewed the provider, transport and focused tests for offline initialisation,
operator-provided numeric loopback only, fixed paths, no redirects or proxies,
local-only generation gate, rejection of cloud metadata, capped response
reads, stream validation and cancellation, exact preview agreement and
pre/post generation tag identity. No blocking provider issue found.
The comparison now preserves lab elapsed provider-call time separately
from the runtime's reported counters and timings. The reported tag/digest
records observed identity and the adapter retains unverified internal context.
No provider file was changed in this work.

## Verification

- Focused pytest command covering the terminal client, Ollama provider,
  docs, Guides registered GET inventory and the examples README passed
  **100 tests**. The new CLI tests used a temporary loopback lab and real
  saved model weights. Initial runs failed for the missing client and missing
  saved-encoder CLI option before each was implemented.
- The BM25 run returned 0.5304082773 for the one matching passage.
  A saved scratch-encoder run returned a dot product and cosine of
  0.6496589184 with both recorded vector lengths 1.0. Its two passage
  vectors had no second independent projection axis and were labelled
  rank deficient.
- The native terminal test recorded 78 input tokens without passages and
  122 with the selected passage in a 256-token context. Both arms recorded
  two new tokens. Reload returned the same comparison and the checkpoint
  file hash matched before and after. The missing-word case previewed a
  deliberate model-only arm. The conflict case returned both original facts.
- The web Guides catalogue and rendering suite passed **17 tests**,
  including all rendered local targets. `git diff --check` passed.

```sh
cd server
UV_CACHE_DIR=/private/tmp/modellab-rag-uv-cache uv run --no-sync --offline pytest -q -n 0 \
  --basetemp /private/tmp/modellab-rag-doc-final tests/test_knowledge_example.py \
  tests/test_knowledge_ollama.py tests/test_docs.py tests/test_guides.py \
  tests/test_examples.py::test_readme_lists_every_example
```

```sh
cd web
pnpm exec vitest run src/features/guides/catalogue.test.ts src/features/guides/GuideMarkdown.test.tsx
```

Ollama provider unit tests were rerun. The existing provider report contains
the isolated real-runtime observation. This task verified the real native
and saved-encoder Terminal journeys. Browser screenshots, final whole-change
review and deployment remain with release integration.
