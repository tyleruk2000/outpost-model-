# Task 6 report

## Frozen example and guide for independent review

The worked example makes a temporary dataset and character tokeniser using the installed lab package. It counts the training IDs only, saves the model, reopens it through the validated portable reader, inspects a seen and an absent history, samples using the shared CPU sampler and scores two genuine held-back targets. In the worked trigram the seen candidate gets 14/16 and an absent history gives 1/3. The held-back mean is 1.4207907968633664 nats per target.

For an app export the script accepts the actual file, exact prompt IDs, chosen candidate, seed, draw count, temperature and top-k. It checks saved privacy before generation and supports inspection/evaluation with zero draws. Supplying the original lab data directory explicitly enables evaluation on verified original source, tokeniser and token files. The narrow extraction of `evaluate_baseline` from `evaluate_saved` shares the existing provenance and scoring path while permitting the exported table to be evaluated after deletion of the original saved-model entry. The ordinary API still opens and validates its saved model by catalogue ID.

The fresh-process test fits a private byte-pair fixture through the real app, records its inspection, draws and held-back score, exports it and deletes the catalogue model. Real CLI invocations check that generation needs consent and reproduce the two probabilities in each draw, joined IDs and decoded text, input evidence, per-target examples, mean, range and digest. Editing the original validation text then causes refusal. The test compares the bytes of the export before and after, checks the catalogue model stays deleted and verifies the default data directory was never created. Corpus contents are confined to test fixtures.

The guide covers the worked fractions, the absence of backoff for a missing full trigram history, the two GPT context policies, the independent target digest, three single-variable experiments and an absent-history check. It describes the full pinned documentation corpus separately from repeated-text and constructed stress inputs, includes the corrected Task 3 fit/export/stream measurements and Task 4 CPU calibration, and gives refusals and retry paths. Guide links resolve the three selected source excerpts and the runnable local example. Links from the real-world guide distinguish Outpost documentation, a local folder and selected MCP passages with their captured provenance.

Frozen example/guide paths:

- `examples/ngram_baseline.py`, `examples/README.md`, `server/tests/test_examples.py`
- `server/modellab/ngram/evaluation.py` (only the extracted evaluation entry point and delegation from the existing API; Task 5 owns the scoring excerpt markers)
- `docs/concepts/ngram-baseline.md`, `docs/real-world/training.md`, `docs/learning-path.md`, `docs/glossary.md`, `docs/architecture.md`, `docs/data-reset.md`, `README.md`
- `web/src/features/guides/guideCatalogue.json`, `web/src/features/guides/guideAssets.ts`, `web/src/features/guides/links.ts`
- This report, `docs/superpowers/handoff/2026-11-30-ngram/task-6-report.md`

From `server/`:

```sh
PYTHONPATH=. UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/ngram-task6-uv uv run --offline pytest -n 0 tests/test_examples.py -k ngram --tb=short -q
PYTHONPATH=. MODELLAB_THREADS=1 UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/ngram-task6-uv uv run --offline pytest -n 0 tests/test_examples.py tests/test_docs.py tests/test_guides.py tests/test_source.py tests/test_ngram_evaluation.py -q --tb=short
```

The pre-implementation run failed both cases on the missing script in 0.86 s. The focused rerun passed both in 5.31 s. The combined run passed **108 tests in 31.36 s**. From `web/`, `pnpm exec vitest run src/features/guides` passed **22 tests in 2.59 s**. An earlier `pnpm test --run` spelling was rejected by pnpm before running tests.

## Browser journey

Browser plugin not available. The installed Chromium and Playwright ran against the built app served by its own Python process with private data on a spare loopback port. A pre-implementation copy of the current committed source omitted the new UI. Opening `/ngram` there failed the expected heading check in 1.7 s, then the server shut down. The first in-process port acquisition was blocked by the local execution environment; the same command with local-port permission ran. Builds and browser data used a separate temporary source copy and the installed dependencies. The owner's preview and its data were not used.

The implemented real browser test is `e2e/ngram.spec.ts`. Final browser results and independent reviews are pending. The controller owns full-repository verification, commit and sign-off.

A neighbour test caught that a new second-level heading in the learning path changed its established lesson sequence. The counting activity now sits under Text and tokenisation as a subsection. From `web/`, `pnpm exec vitest run src/features/learn/LearningPath.test.tsx src/features/guides` passed **25 tests in 2.21 s** after this correction.

## Frozen browser journey for independent review

From the isolated source copy at `/private/tmp/ngram-journey.rRsb6f/`, the following used the installed packages, actual FastAPI app, real CPU training and bundled Chromium:

```sh
PYTHONPATH=/private/tmp/ngram-journey.rRsb6f/server UV_NO_SYNC=1 MODELLAB_LEARNING_SCREENSHOTS=1 pnpm --dir e2e exec playwright test ngram.spec.ts --trace off
```

**1 passed in 9.9 s**, including build and startup (journey 6.0 s). Server listened at `http://127.0.0.1:55488` and shut down cleanly. The journey created an isolated private dataset and character tokeniser, fitted and reopened a trigram, read an observed count, an absent candidate and a missing history, exercised private consent and inspected exact generated IDs. It scored alone, followed the prefilled Train link, completed a four-step Tiny CPU run, and scored again with saved step 4. The independently constructed 128-target digest matched in both standalone and paired modes. At the same target indices 1–128 the displayed means were 0.00246607 (N-gram), 0.951656 (equal-history GPT) and 0.953076 (native GPT) nats per target on this fixture. The test checked the export's header and a real count row, confirmed deletion and focus return, opened the worked guide, verified all four Mermaid diagrams loaded and followed the guide back to the lab.

Desktop Chromium covered model setup and generation. Both light and dark themes passed at 390 × 844 with visible numeric score alternatives, a zero-overflow document-width check, reference identity, target digest and per-target history lengths. Keyboard checks covered Tab, visible focus ring, Enter and private consent with Space. The test blocked off-origin requests and reported no page or browser-console errors. Node printed its existing FORCE_COLOR/NO_COLOR environment notice. Earlier journey drafts exposed locator mismatches on populated labels and a Tab assumption that skipped two genuine links. The final test uses the rendered accessible names and real focus order. The screenshots were inspected locally under the isolated test-results folder as `ngram-scores-light.png` and `ngram-scores-dark.png`; no screenshot or corpus was added to the repository.

The screenshots exposed an imprecise sentence in Task 5's score panel about perplexity 4 versus loss ln(4). The finding was passed to the UI implementer. The browser journey is frozen for independent technical review. Full-repository gates, deployment and review sign-off belong to the controller.

## Independent example and guide review correction 1

The guide now describes the measured 32 **batches** across the two GPT scoring policies. Within each batch the implementation groups windows by length for its forwards. The glossary defines geometric mean with two next-token probabilities and explains a multiply-accumulate as one multiplication whose product is added to a running total. The CLI and scoring implementation received no changes in this round.

Edited paths for this correction were `docs/concepts/ngram-baseline.md`, `docs/glossary.md` and this report. From `server/`, `PYTHONPATH=. MODELLAB_THREADS=1 UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/ngram-task6-uv uv run --offline pytest -n 0 tests/test_docs.py tests/test_guides.py tests/test_source.py -q --tb=short` passed **46 tests in 0.85 s**. From `web/`, `pnpm exec vitest run src/features/learn/LearningPath.test.tsx src/features/guides` passed **25 tests in 2.94 s**. The browser journey and its checked output are recorded above. Ready for independent re-review.
