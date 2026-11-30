# Task requirements

### Task 6. Verify the lesson and reproduce it outside the app

- [ ] Add a fresh-process case in `server/tests/test_examples.py` and `e2e/ngram.spec.ts`. Confirm missing example/page outcomes fail. Build `examples/ngram_baseline.py` using the actual core and validated artefact reader, with an entirely local worked fit, seen/unseen inspection, save/reload, seeded draws and held-back scoring. Provide a CLI path for a real app export plus prompt IDs, candidate and seed, and explicit matching lab data for re-evaluation. Verify numbers and target digest against the API in a separate process. Private exported models still require explicit consent for example generation.
- [ ] Add `docs/concepts/ngram-baseline.md` to `web/src/features/guides/guideCatalogue.json`; link it and the page in `docs/real-world/training.md`, `docs/learning-path.md`, `README.md` and `examples/README.md`. Describe the on-disk collection and reset in `docs/architecture.md` and `docs/data-reset.md`. Register new terms in `docs/glossary.md`. Use accessible diagrams for counting versus inference, add-k arithmetic and bias, unseen histories, sampling, and equal/native-context comparison. Explain flat blank-line separators, sparse memory growth, the value of a baseline, neural sharing across histories, and limits on claims about answers. Provide three single-variable exercises (order, smoothing, sampling) and an absent-history test. Record the measurements underlying the fit/generation/evaluation limits, their procedure and explicit retry guidance. Link to exact CLI and source.
- [ ] Link the guide to the live excerpts from task 5, then check Guides catalogue route/source allowlists against `server/tests/test_guides.py` and `web/src/features/guides/catalogue.test.ts`, including any newly linked example. Run `uv run pytest tests/test_examples.py tests/test_docs.py tests/test_guides.py tests/test_source.py` and relevant web guide tests.
- [ ] Real browser journey, offline except loopback, using Playwright's temporary data, spare port and actual serving stack: make dataset/tokeniser and real short GPT, fit from UI, reopen, inspect an observed and unseen count, continue, score alone, compare with the named step, download/export and delete. Observe three scores on one target range. Verify keyboard navigation/activation, visible focus, readable numeric alternatives, no horizontal page overflow at 390 px and both themes. Run `pnpm --dir e2e exec playwright test ngram.spec.ts --trace off` from the repository, using private fixtures and preserving the owner's preview.
- [ ] Controller runs the complete repository gates, reviews the whole change independently and resolves findings. Run `cd server && uv run pytest`, `cd web && pnpm test && pnpm typecheck && pnpm build`, and `pnpm --dir e2e exec playwright test --trace off`. Record actual outcomes, supported limits, any outstanding environmental checks and reviewed commits before closing this slice. The broader model-family ticket stays open.


## Global constraints

- Use branch `claude/friendly-edison-ja2seg`, local tools, temporary test data and the installed environments. Preserve the owner's running lab. The controller runs repository gates, makes small explicit-path commits after green checks and records independent reviews.
- The shipped surface is the N-gram lab. Existing GPT algorithms, training charts, Explore, scripted Chat, model-kind discovery and Outpost keep their current contracts. No new packages or remote calls.
- All measured results come from the chosen artefact and inputs. Label worked arithmetic, use British spelling and sentence case, register new teaching terms, match both themes and support keyboard use at 390 px.
- Navigation and selection may read metadata. Training, continuation, evaluation, export and deletion require an explicit action. Validation IDs never enter a fitted count table.


## Capacity teaching from measured evidence

Use the Task1 report's actual measurements to explain why equal-length text
streams can use different counting memory: repeated histories reuse rows,
whereas many distinct histories create new rows and pairs. Include a compact
visual comparison alongside the numeric table, with each vocabulary and fixture
labelled. Distinguish full pinned Outpost corpus measurements from constructed
stress inputs; do not imply a general machine-independent capacity result.
Task3's persistence measurements set the final UI limits and take precedence over
Task1's provisional values. Describe 256 as a configurable generation budget,
not a learned context length, vocabulary size, or limit on training data.

## Parallel documentation and UI ownership

After Task 4's independent review is approved, the controller may run the
example/documentation part of this task alongside Task 5. Those parts use the
reviewed Python/API contracts. The browser journey waits for Task 5's rendered
controls and final labels. Task 5 owns the source region markers, excerpt
registry, frontend types and explanation contexts; this task owns the guide,
example, example tests, guide catalogue, glossary and documentation links.
Agree the three excerpt names with the Task 5 implementer before linking them.
Do not overwrite either implementer's files.

Include the new Outpost MCP source in the real-world data discussion: it captures
selected returned passages from a running server, with their saved provenance,
rather than claiming to export or keep synchronised the whole library. The
existing local-folder source and Outpost documentation corpus are different
inputs. The importer is reviewed and documented in `docs/data-pipeline.md`.
