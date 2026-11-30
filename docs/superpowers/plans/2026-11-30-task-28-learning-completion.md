# Task 28 learning completion implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement these independently reviewable parts of the existing Task 28. The controller owns integration and full gates. Do not start before Tasks 30 and 31 finish.

**Goal:** Complete the approved documentation/Guides/learning-path task with real checkpoint calculations and verified outside-app workflows for a learner starting from zero.

**Architecture:** Reader Markdown remains the source of truth. A lazy Guides renderer and local catalogue serve those files; the Learning path uses the same document renderer and selected-checkpoint evidence. An independent, optional standard-tools example demonstrates the practical workflow without changing the teaching server's dependencies.

**Tech Stack:** Existing React/TypeScript, FastAPI/PyTorch and visual tokens; locally bundled react-markdown/GFM and Mermaid where appropriate; separately pinned standard Python training tools.

**Spec:** `docs/superpowers/specs/2026-11-30-task-28-learning-extension.md`, together with `docs/superpowers/handoff/2026-11-29-deeper-look/task-28-brief.md` and the approved Deeper look design.

## Global constraints

- The handoff global constraints still bind; use British spelling, sentence case and plain words.
- Every shown numeric result comes from the selected model/prompt/run or an explicitly recorded executed example. Conceptual diagrams may use words and arrows.
- Loading, empty, unavailable and error states; keyboard use and no horizontal page overflow at 390 px; design tokens in both themes.
- Existing checkpoints and tokenisers retain their meaning. The new calculation is CPU inspection through the adapter and existing placed-weight handling.
- No automatic external requests. Documents, source references, images and diagrams are local build assets; new example dependencies are optional and isolated.
- Later programme applications are described accurately as future work. No personal learner details in reader docs.
- Each part has focused red/green checks and independent review; full integration gates run once the parts settle, then e2e twice as Task 28 requires.

## Review focus

1. An empty or disconnected lab must never invent a sample result; pin in the checkpoint lesson tests.
2. Raw HTML, unsafe URLs, encoded traversal and external images must not execute or fetch automatically; pin in renderer/link tests.
3. Duplicate headings, source line links, images and newly added documents must remain navigable from the shipped build; pin catalogue/anchor tests and a browser journey.
4. Prompt/layer/step changes and concurrent inspection must not show another selection's stale numbers or alter saved weights; pin calculation and component tests.
5. Outside-app commands must work with only their declared environment and saved files, keep evaluation documents separate and fail on missing inputs; pin an independent subprocess smoke run.

## Part A — Reader Guides and local diagrams

**Files:** Create `web/src/features/guides/{Guides.tsx,GuideDocument.tsx,GuideMarkdown.tsx,GuideDiagram.tsx,catalogue.ts,links.ts,guideSlugs.ts,guides.css,Guides.test.tsx,GuideMarkdown.test.tsx}`. Modify `web/src/app/{routes.tsx,nav.ts}`, `web/package.json`, `web/pnpm-lock.yaml`, `THIRD-PARTY.md`; add catalogue/anchor checks to `server/tests/test_docs.py` or a focused `server/tests/test_guides.py`.

**Interfaces:** `/guides` contents/search, `/guides/:slug` reader and a known-source view under `/guides/source/*`. `GuideMarkdown({text, sourcePath})` resolves relative links against the repository-relative source path. Export `guideHref(sourcePath, anchor?)` and `guideForScreen` from the small no-content `guideSlugs.ts` module for later help links. Screen links in reader files may use the documented default lab origin http://127.0.0.1:8321; the renderer maps recognised app routes to the current local router, preserving query/fragment, so network mode and alternate ports work. Other HTTP(S) URLs remain explicit external navigation. API links retain ordinary same-origin HTTP navigation rather than becoming a client-side NotFound. A pure heading-slug function handles duplicate headings consistently with the on-page contents.

- [x] Write failing tests: all reader documents and README/CONTRIBUTING/THIRD-PARTY appear in grouped contents; an uncatalogued new reader file fails; duplicate anchors, relative links, code-copy, local images and source line targets work.
- [x] Add unsafe URL/HTML/traversal/external-image cases; assert no automatic request or executable raw HTML. Missing document/asset is an explained state.
- [x] Implement the lazy catalogue and renderer, search, on-page contents, keyboard focus after navigation and glossary-first-mention links outside headings/code/existing links. Bundle only known assets/source references; never add an arbitrary file API.
- [x] Render conceptual Mermaid diagrams locally in strict mode with theme tokens and text alternatives. Avoid loading the renderer on screens without diagrams; verify no CDN/font/image request.
- [x] Run focused web tests, typecheck/build and docs checks. Review this part before dependent LearningPath integration. Controller integrates final screen-help links once the catalogue is settled.

## Part B — Actual neuron calculation and the eight learning outcomes

**Files:** Create `server/modellab/inspect/neuron_lesson.py`, `server/tests/test_neuron_lesson.py`, `web/src/features/learn/{CheckpointLesson.tsx,CheckpointLesson.test.tsx}`. Modify `server/modellab/inspect/routes.py`, snippets/excerpts only as needed for standalone reproduction, `web/src/features/learn/{LearningPath.tsx,LearningPath.test.tsx,learning.css}`, API types, `web/src/features/tokenisers/{NewTokeniserForm.tsx,Tokenisers.test.tsx}`, `docs/concepts/tokens.md`, and `docs/learning-path.md`.

**Interface:** `POST /api/runs/{run_id}/neurons/calculation` accepts `{step?, text? | ids?, position?, layer, neuron}`; exactly one text/ID source. Return selected run/step/token identities, `truncated`, layer/neuron, full `inputs`, `weights`, `products`, `bias`, `weighted_sum`, `pre_activation`, `activation`, `activation_function: "gelu"`, and model dimensions. The arrays have exactly the input width. If resolve_prompt retains only the context-sized suffix, show that fact and the actual retained tokens prominently; never hide the context limit. Reuse `resolve_prompt`, adapter loading/ability validation and checkpoint placement; retain finite-value checks. This calculation is explicitly for the hand-written GPT; do not assume that another kind advertising neurons exposes GPT modules. Reject unsupported kinds with ability_unavailable and explain the scope in the UI. The dedicated endpoint has the same network authentication as other API routes.

- [x] Write a failing test against a saved checkpoint that compares the complete calculation with the actual selected module's input/output; test every array element, sum/bias/GELU and shapes with floating-point tolerance, not just displayed summaries.
- [x] Cover changed prompt/position/layer/step, residual and normalisation switches, absent MLP, unsupported model kind, invalid IDs/bounds, non-finite weights, external-weight disconnect and two concurrent prompts. Confirm saved state dictionaries are unchanged.
- [x] Implement using request-local Capture and the real modules: Capture.resid[layer] is the block input; recompute that block's actual attention/residual/normalisation path to reach its MLP input. Avoid shared forward hooks or changing the core teaching arithmetic. Verify the result against the real full forward pass in the test.
- [x] Replace ToyNeuron and illustrative token IDs with the saved-checkpoint lesson. Show a flow, signed contribution chart, complete inspectable table, bias and GELU result. Let the first experiment change the prompt. Show how this neuron sits in the wider layer and MLP. Add runnable Reproduce this and the real code excerpt.
- [x] Use GuideMarkdown for the Learning path so document links, code and diagrams really render. Cover tokenisation, embeddings, networks, attention, backpropagation, loss, infrastructure and inference with an action, actual observation and check-yourself question for each.
- [x] Preserve old tokenisers and their ID mappings; remove the blanket character-first recommendation from the creation form and explain the two real choices. Make the practical byte-pair route prominent for new experiments and show actual spaces/punctuation/fragments/byte pieces, including undecodable individual byte tokens honestly.
- [x] Run focused server/web tests and keyboard/390 px component checks. Review complete calculations and lesson states before final e2e.

## Part C — Standard tools outside the app and complete concept guides

**Files:** Create `examples/standard_tools/{pyproject.toml,uv.lock,train.py,adapt.py,inspect_saved.py,README.md}`, `docs/standard-tools.md`, `docs/storage-and-timing.md`, `docs/chat-and-generation.md`, `docs/concepts/{following-one-token,one-training-step,attribution-and-ablation,surprise,neurons,gpu-infrastructure}.md`. Modify `docs/concepts/README.md`, `docs/{glossary,build-your-own,experiments}.md`, `README.md`, `CONTRIBUTING.md`, `docs/{architecture,adding-a-model-kind,walkthrough}.md` and third-party notices as needed. Coordinate these shared docs with the controller and Part A; do not overwrite their changes.

**Interfaces:** A separate uv project with exact tested dependency versions and lock. `train.py --texts DIR --output DIR --steps N` writes a standard saved model/tokeniser, actual metrics and split/provenance records. `inspect_saved.py --model DIR --prompt TEXT` reloads in a separate process and prints actual tokens/probabilities/generation. `adapt.py --model DIR --texts DIR --output DIR --steps N` keeps the loaded model's tokeniser and writes an adapter plus measured evaluation. Default examples use local files and local models, with no implicit Hub download.

- [x] Establish tests/smoke assertions before implementation: no evaluation document appears in training, outputs contain saved weights/tokeniser/metrics, reload works without importing modellab, and the adapter reloads on its matching base with unchanged vocabulary. Invalid or insufficient input gives an actionable error.
- [x] Verify and pin standard APIs/packages in the isolated project; implement actual small CPU training, held-out evaluation and generation. Record configuration, versions and measured outcomes. Tiny test settings exercise the real path; do not claim useful prose quality.
- [x] Run from a fresh process with only the declared optional environment and local input. Check no network request is needed. Test both scratch and adapter paths. Do not install these dependencies into server/.venv.
- [x] Write concept guides in the required form: plain idea; arithmetic and shapes in the code's names; See it; Read it; common misunderstandings. Add conceptual box diagrams and links to actual measured screens. Explain CPU/GPU memory/bandwidth and multi-card/machine parallelism with explicit measured-versus-described scope.
- [x] Explain how to substitute a compatible pretrained model and its exact tokeniser, and distinguish fine-tuning, retrieval, embeddings, generation and task evaluation. Use primary references; no unverified generic claim that every model architecture works with this example. Link the measured export limitations.
- [x] Explain storage locations/archive/reset boundaries and logical timing versus physical disk traffic in the storage guide. Explain text completion versus instruction-following chat, context windows, reply budgets and actual stop/continue behaviour in the chat guide. Update Ways to run it, all screen maps and architecture/API/storage/queue descriptions, model-kind abilities and later programme status. Every reader document joins the Guides catalogue and links back to the relevant screen.

## Part D — Full beginner audit and end-to-end completion

**Files:** All affected feature help/topic files, `web/src/components/ExplainPanel.tsx`, `e2e/lab.spec.ts`, `docs/screenshots/*`, `server/tests/test_docs.py`, and the Task 28 report/ledger. Any additional actionable issue found gets a Bead and a bounded fix.

- [x] Audit each actual screen: Datasets list/build/detail/statistics/pipeline/export, Tokenisers list/detail/create, Train/experiments, Runs/Compare/timing/hardware/checkpoints, every Explore panel, Chat, Downloads, Storage, Settings, Map, Resources, Learning path and Guides. Record purpose, first action, provenance, change, interpretation, experiment, advanced route and all four states. Fix gaps, not just add generic repeated introductory text.
- [x] Verify all eight outcomes end to end, every new term in the glossary, every guide/source/route/anchor/image reference, every appropriate panel's Reproduce this and help links. Distinguish the header's preferred processor from the run's actual processor and every configured limit from the real stop reason.
- [x] Implement the required offline browser journey: upload + pasted text, paired Tiny experiment, Compare, three Walkthrough steps, head ablation changing odds, Surprise, One step twice and an explicitly enabled /v1 completion. Add real checkpoint lesson/Guides/search/copy/anchor checks and relevant empty/error/offline cases.
- [x] Capture current screenshots from actual measured local runs in both themes and inspect the rendered pages at desktop and 390 px. Keep charts/tables readable; allow scroll within wide code/table panels, not horizontal page overflow.
- [ ] Run server gate alone, full web gates and end-to-end twice after fixes settle. Independently review the combined task, close the learning/Guides child tickets with evidence, commit/push explicit paths, then proceed to whole-branch deferred findings as the original handoff requires.

The existing Task 28/37/40 and .28.6–.8 Beads track this work. This plan refines
those tickets; it does not open the later tuning, embedding or knowledge-base
application projects early.

## Controller status, 30 November

Parts A–C functionality and reader material have passed independent review after the documented fix rounds. Part A still has a separate dependency licence decision (lab-hny.28.25); checked implementation steps do not resolve that decision or claim whole-task completion. Part D audit and implementation are present. Server/web gates and twice-repeated browser checks pass; the whole-branch review/fix wave remains in progress. Checked audit items do not waive the explicitly filed remaining findings. See the handoff ledger and per-part reports for evidence.
