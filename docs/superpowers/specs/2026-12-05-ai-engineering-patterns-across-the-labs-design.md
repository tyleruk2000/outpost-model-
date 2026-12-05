# AI engineering patterns across the labs

Ticket `lab-4gh.2` (parent `lab-4gh`). Proposed 5 December 2026; needs the owner's agreement before building. The ticket says to reuse the real-world manual (`docs/real-world/`, eleven chapters) and not write a second cookbook. This design adds the connecting piece only.

## What the person will see and do

A **Patterns** view on the existing Map screen (`/map`, `web/src/features/map/MapScreen.tsx`), as a second tab beside the stack drawing.

1. A table, one row per pattern: the practical problem it solves, a status (**Runs in the lab**, **Explained only**, **Not in the lab yet**), where to see it, what number that place measures, and the manual section.
2. Selecting a row opens its card: a short flow diagram, the trade-off, a common failure, a **Open in the lab** link that keeps the selected run or model where the target screen supports it, and **Show my latest measurement**.
3. **Show my latest measurement** reads saved local evidence only (for example the last run's held-back loss and tokens per second, or the last chat reply's time to first token). With none saved, it says so and names the action that would produce one. It never starts training or generation.
4. A filter for status, so the gaps are as visible as the strengths.

## What they will learn

The recurring engineering patterns by their industry names, and how to tell a demonstrated, measured pattern from one only described.

## What is real and measured

Statuses come from this inventory (read from code, not verified in the browser):

| Pattern | Status | Where, and the measured number |
| --- | --- | --- |
| Held-back evaluation | Runs | `/runs` (`training/loop.py`: validation loss); `/ngram` (`ngram/evaluation.py`: held-back mean loss) |
| Baseline | Runs | `/ngram`, `web/src/features/ngram/HeldBackScores.tsx` |
| Retrieval before generation, reranking | Runs | `/knowledge` (`knowledge/retrieval.py`, `practice_lesson.py`: ranks, rank movement, elapsed ms) |
| Attention (KV) cache | Runs | Explore, `explore/InferenceView.tsx` and `model/sampling.py`: timed with and without |
| Training batches | Runs | `/train`, `/runs`: tokens per second |
| Quantisation | Partly | Embeddings, `embeddings/MiniLMOnnx.tsx`, `embeddings/export_routes.py`: q8 against fp32 cosine; none for the GPTs |
| Adapters (LoRA) | Runs | Fine-tuning, `fine_tuning/gpt2_training.py`: held-out loss before and after |
| Prompt assembly | Partly | `knowledge/prompts.py`, `knowledge/PromptEvidence.tsx`; no chat-template viewer |
| Tracing and observability | Runs | `/recorder`, `recorder/capture.py`: raw exchanges and timings |
| Latency budget | Runs | Chat, `chat/measurements.py`: time to first token, later-token wall time |
| Context budget | Runs | `knowledge/native.py`: capacity, input tokens, `context_budget` |
| Checkpoints and resume; seeds | Runs | `/runs` Pause, Resume, Continue; `training/experiments.py` three seeds |
| Streaming | Runs | Chat SSE, `chat/routes.py` |
| Experiment tracking, data versioning | Explained only | `docs/mlflow-tracking.md`, `docs/delta-lake.md`, `examples/data_tools/` |
| Tool use | Explained only | `docs/real-world/agents.md`; recorder shows Outpost's tool rounds |
| Guardrails | Not in the lab | none |
| Response or embedding cache; batched serving | Not in the lab | none |
| Money cost | Not in the lab | no figure; only time and tokens are measured |

The map itself measures nothing; each number comes from the linked screen's existing code path.

## How it is done in real work, and where the lab's small version differs

Each card links its `docs/real-world/` chapter, which carries its own sources (for example Anthropic's "Building effective agents" and Ollama's tool-calling documentation in `agents.md`; to verify before quoting on the map). Each card states the scale difference in one line, for example a single local worker instead of a serving fleet.

## What exists already

`web/src/features/map/{MapScreen.tsx,layers.ts}`, `docs/real-world/README.md` and chapters, the screens and server files in the table, Guides link checking in `web/src/features/guides/catalogue.test.ts`.

## What will be built

1. `web/src/features/map/patterns.ts`: typed rows (problem, status, route, server source path, measurement field, manual anchor).
2. Test: every route resolves (reuse `targetProblem` from `catalogue.test.ts`), every manual anchor exists, every server path exists, no "Runs" row without a measurement field.
3. Server: one read-only `GET /api/patterns/latest` that gathers the latest saved values from existing stores, each with its source and time; tests with the `lab` fixture, including the empty state.
4. Web: the Patterns tab, row cards, filter; loading, empty, error; keyboard; 390 px. Vitest.
5. Small follow-ups that close cheap gaps, each separately agreed: generation tokens per second in Chat (data already in `chat/measurements.py`), and a chat-template viewer for an installed Ollama model (`knowledge/ollama.py` already reads templates).

## Out of scope

New labs for guardrails, caching or batched serving (guardrails belong in the agents lab); MLflow inside the server.

## Risks and decisions for the owner

- **A tab on Map or a separate screen?** Recommended: a tab on Map, so the stack and the patterns live together.
- **Show "Not in the lab yet" rows?** Recommended: yes; hiding gaps would overstate the lab.
- **Close the two cheap gaps now?** Recommended: yes for tokens per second; the template viewer after the agents lab design is agreed.

## Needs the Mac's model files?

No. Measurements shown are whatever the owner has already saved.
