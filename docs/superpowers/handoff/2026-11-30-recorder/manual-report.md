# Real-world AI systems manual implementation report

Ticket `lab-4gh.3`. Reader text uses a fictional Morrow tool library
to follow one dry-work-area question and two kinds of inventory
question through preparation, answering, evaluation and operation.

## Reader files

- `docs/real-world/README.md` introduces the nine chapters, the toy
  records, the exercise labels and the offline Outpost/Ollama boundary.
- `docs/real-world/system-overview.md` traces the request, the model
  and application boundary, the data retained at each stage, and
  fault isolation with evidence substituted by hand.
- `docs/real-world/data-workflow.md` covers extraction and provenance,
  grouped train/validation/test splits, transform fitting, leakage
  and search-index preparation. It contrasts the lab's local text rule.
- `docs/real-world/training.md` runs a visible bigram baseline, sizes an
  effective batch, explains checkpoint continuation and low-rank
  updates, and points to the existing offline standard-tools exercise.
- `docs/real-world/search.md` covers source-aligned passage splitting,
  overlap, keyword and dense retrieval, fusion and reranking. It
  distinguishes Outpost's hybrid passage search from its unregistered
  reranker interface and the lab's token-embedding view.
- `docs/real-world/rag.md` follows retrieval, evidence budgeting,
  rewriting, generation and citation checks. It includes a direct
  local request to Outpost's context endpoint.
- `docs/real-world/agents.md` follows typed read-only tool calls,
  routing, a plan with exact-action approval, bounded retries and
  state lifetimes. The reservation is a fictional design, and the
  chapter separately explains Outpost's bounded read-only tools.
- `docs/real-world/evaluation.md` supplies case labels, stage-specific
  measures, exact retrieval arithmetic and paired comparison design.
- `docs/real-world/serving.md` distinguishes Ollama NDJSON from the
  applications' browser streams, covers queue limits, traces,
  reproducible release records and a loopback streaming example.
- `docs/real-world/first-project.md` provides a runnable no-model
  search baseline and optional local Ollama draft, plus a failure-led
  iteration plan.
- `docs/glossary.md` adds a separate alphabetical section for manual
  terminology. Existing glossary entries keep their definitions.
- `web/src/features/guides/guideCatalogue.json` adds one ordered group.
  `README.md` and `docs/learning-path.md` link to the index.

## Source audit on 30 November 2026

All external references below were opened with the web tool, and the
relevant portions were examined. First-party docs and original research
describe the general methods. Outpost claims use the pinned public links
and the local read-only checkout at `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`.

| Chapters | Source and evidence |
| --- | --- |
| Index and overview | Outpost `docs/ai.md`, `modules/answers/provider.ts` (native `/api/chat` and NDJSON), Model lab `chat/routes.py`, `docs/architecture.md`. [Ollama chat reference](https://docs.ollama.com/api/chat) |
| Data | scikit-learn's train-only fitting and group separation examples. Model lab `datasets/store.py` and `datasets/records.py` for the usual 10% trailing-character split. [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) · [Group shuffle split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) |
| Training | Model lab `training/loop.py` for random windows, fixed-seed evaluation and restoration. `examples/standard_tools/{README.md,adapt.py,train.py,inspect_saved.py}` for the separately runnable base-and-adapter workflow. [PyTorch checkpoint example](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html#saving-loading-a-general-checkpoint-for-inference-and-or-resuming-training) · [LoRA paper](https://arxiv.org/abs/2106.09685) · [PEFT settings](https://huggingface.co/docs/peft/main/en/package_reference/lora) |
| Search | Outpost `modules/search/{chunker,service,fusion}.ts`, `modules/retrieval/index.ts`, `modules/semantic/{index,providers}.ts` and `docs/search-by-meaning.md` for local search, fallback and the empty reranker registry. [SQLite FTS5](https://www.sqlite.org/fts5.html#the_bm25_function) · [Faiss metric documentation](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances) · [Original RRF paper](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf) · [Sentence Transformers retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html) · [Ollama embed contract](https://docs.ollama.com/api/embed) |
| Chat with evidence | Outpost `modules/settings/service.ts:42,82`, `modules/answers/index.ts:46,71,92`, `modules/chat/run.ts:175–193,316–352` and `modules/retrieval/index.ts:34–76,99–110,152–174` for the semantic default, five candidates, 6,000-character default, fallback, context assembly and citation references. [Original RAG paper](https://arxiv.org/abs/2005.11401) · [Rewrite–Retrieve–Read](https://arxiv.org/abs/2305.14283) |
| Tools | Outpost `modules/chat/{context,run,tools}.ts` and `test/tools-readonly.test.ts` for tool gates, finite rounds and history. [Ollama tool-calling contract](https://docs.ollama.com/capabilities/tool-calling) · [Anthropic workflow and agent patterns](https://www.anthropic.com/research/building-effective-agents) |
| Evaluation | Model lab `docs/experiments.md` and local experiment routes. Outpost `test/eval/{answers-eval,questions}.ts` supply a separate real evaluator. [scikit-learn on data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) |
| Serving and project | Model lab `chat/routes.py` and `docs/architecture.md` for SSE and queue. Outpost `modules/chat/{index,run}.ts` for browser SSE, reply ownership and busy response. [Ollama streaming](https://docs.ollama.com/api/streaming) · [Ollama local FAQ](https://docs.ollama.com/faq) · [OpenTelemetry signals](https://opentelemetry.io/docs/concepts/signals/) · [Prometheus latency quantiles](https://prometheus.io/docs/practices/histograms/) · [Ollama chat contract](https://docs.ollama.com/api/chat) |

The ACM paper URL returned 403 and the pinned PEFT web path was
unavailable through the source tool. The manual uses the Waterloo
author copy of the RRF paper and accessible current PEFT documentation.
Outpost examples use the local native Ollama path and do not describe
other model servers as part of this setup. Explicit Model lab downloads
and separate setup downloads remain distinct from offline inference.

The `Try in this lab` destinations were audited against the existing
route catalogue, feature panels, application documentation and source.
The lab's Chat does no retrieval, the embeddings panel shows token
vectors, and current paired runs train GPT. Recorder (`lab-5rj.5.1`),
n-gram (`lab-4gh.1.1`), sentence embeddings (`lab-lf3`),
knowledge-base work (`lab-djc`, `lab-djc.2`) and agents
(`lab-lsz`, `lab-lsz.2`) are labelled as planned lab work. No
future screen or endpoint is linked. All chapter diagrams have
accessible titles and prose descriptions.

## Verification

- `cd server && .venv/bin/python -m pytest tests/test_docs.py tests/test_guides.py`
  passed 23 tests in 1.71 s. The initial `uv run --offline` command
  could not create a temporary lock under the default home cache, so
  the test used the already installed project environment directly.
- `cd web && pnpm test src/features/guides/GuideMarkdown.test.tsx src/features/guides/Guides.test.tsx src/features/guides/catalogue.test.ts`
  passed 21 tests over three files. The catalogue test covers local
  screens, reader links, heading links and local source links.
- Parsed all 21 diagrams with the pinned Mermaid 12.4.0 package using
  its strict configuration and the GuideDiagram input restrictions.
  All had accessible titles and descriptions. This was parse
  verification. The controller has the separate rendered browser check.
- Extracted the 11 fenced Python/shell examples from the Markdown and
  ran them with Python 3 and shell syntax checks. The finder chose the
  two expected current passages, abstained on PX-90 and returned both
  desks for the unqualified question. The modified family split failed
  its assertion. The Python bigram, fusion, source packing, tool-loop
  and evaluation outputs matched the documented values. The optional
  HTTP examples were exercised against fixture stubs, checking exact
  loopback address, method and JSON. Those checks did not run an
  Ollama model, install the standard-tools example or open a live
  Outpost service.
- Independently verified the arithmetic for 512 targets per batch
  and 204,800 presentations, 8,192 versus 262,144 LoRA entries and
  3.125%, 30 total versus 24 distinct chunk token positions, 1,200
  input tokens for evidence, 40 decode tokens per second and the
  nearest-rank p95 of 220 ms. Fixture output checks also verified
  the 0.75 retrieval metric means and the 0.1667 fused score.
- `git diff --check` passed. No runtime or dependency files changed
  for the manual. No commit or publication was made in this task.

Independent reader review, rendered browser checks and full repository
gates belong to the controller. The later RAG and agent lab tickets
can use the manual's fixtures and add measured interactive comparisons.

## Corrections after independent reader review

- `lab-4gh.3.1`: The original finder returned no passage for both
  `PX-17` and `Open the right manual for PX-17`, reproduced by running
  the reviewed snapshot's Python block. The revised snippet recognises
  explicit navigation phrases and returns the two current PX-17
  extracts. Unknown PX-90 and a request for the known PX-17's absent
  voltage both print “No supporting passage found.” The original rain
  and return queries still select the proper first result. An
  unqualified return lookup yields both desks. The text also shows
  why a matching “return” term does not establish Sunday hours.
- `lab-4gh.3.2`: Stop works between steps, saves the last completed
  update if needed, and Continue starts at the next step from the
  saved checkpoint. An interruption past the last saved checkpoint
  can replay the later work. Random windows are the default and the
  shuffled epoch option is available. The source was checked at
  `server/modellab/training/loop.py:344–362,479–520,543–550`. Probes
  covered ordinary stop, stop before any update, uninterrupted versus
  resumed loss, the interrupted run API, both sampling choices and
  epoch continuation.
- `lab-4gh.3.3`: The standalone reservation exercise uses a trusted
  fixture approval and a test clock. Missing approval, changed hours,
  expiry and a competing reservation for a booked date are refused.
  One approved booking is written into the in-memory fixture. An
  identical replay after approval expiry returns its previous receipt.
  The final assertion verifies a booking count of one. The exercise
  distinguishes the single-process demonstration from a durable
  production booking and replay record.
- `lab-4gh.3.4`: The index now explains how to copy Python into a
  plain-text file, run it from the terminal, and identify examples
  with extra prerequisites.
- `lab-4gh.3.5`: The offline cosine example ranks three hand-chosen
  passage vectors at 1.00, 0.80 and 0.00. The dot products and lengths
  are shown. Scaling the second vector by ten preserved the ranking
  and score when run. The text explains that equal dimensions alone
  do not make separate embedding spaces compatible.

Executed all 13 fenced Python and shell blocks using the same
extraction approach as above, including the 11 previous blocks.
Regression, value and loopback-stub checks passed. Focused server
verification covered 29 tests consisting of `tests/test_docs.py`,
`tests/test_guides.py` and six tests from `tests/test_loop.py`,
`tests/test_runs_api.py` and `tests/test_shards.py`. The three
Guides web files passed all 21 tests. A byte-for-byte comparison
against the reviewed snapshot showed that all 21 Mermaid blocks
are unchanged in the correction. `git diff --check` passed.
Scoped independent reader re-review and full gates are owned by
the controller.

## Controller acceptance

Independent reader review approved the corrected pages. The full server suite
passed 1,953 tests with four platform skips (136.53 seconds). All 969 web tests,
typecheck and build passed. The 13 end-to-end browser journeys passed in 44.7
seconds. Separately, all 21 manual diagrams rendered at desktop and phone widths
in both themes, with keyboard navigation and code copying verified. Temporary
servers shut down. The parent ticket and all five review findings are closed.
