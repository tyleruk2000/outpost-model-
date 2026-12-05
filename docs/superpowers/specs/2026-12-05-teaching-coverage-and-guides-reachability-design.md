# Teaching coverage and Guides reachability

Two checks the owner asked for, 5 December 2026. Needs the owner's agreement before building. The inventory below was made by reading code only: **not verified in the browser**. It is meant to move into `docs/CURRENT-STATE.md` later.

## (a) Teaching coverage

`W` = `web/src/features`, `S` = `server/modellab`.

| Topic | Where it is taught (screen, component) | What is measured live | What is missing |
| --- | --- | --- | --- |
| Tokenisation | Tokenisers, `W/tokenisers/EncodeBox.tsx`, `MergeReplay.tsx`; Learn, `W/learn/TokeniserLesson*.tsx` | Your text encoded with a fitted vocabulary (`S/tokenisers/`) | — |
| Embeddings | Explore, `W/explore/EmbeddingsPanel.tsx`, `VocabMap.tsx`; Microscope, `W/microscope/embeddings/EmbeddingPlot.tsx` | Rows from a saved checkpoint (`S/inspect/service.py`); movement between saves (`docs/inspect-embedding-movement.md`) | — |
| Neural networks (feed-forward) | Tiny laboratory, `W/tiny/TinyVisualsNetwork.tsx`; Explore, `W/explore/Neurons.tsx` | Tiny lab activations captured; GPT neuron firing indexed (`S/inspect/neurons.py`) | No drawing of the main GPT's feed-forward layer itself |
| Attention and heatmaps | Explore, `W/explore/AttentionPanel.tsx`; `W/microscope/tensors/TensorReadout.tsx` | Weights from a checkpoint on your prompt (`S/model/gpt.py`) | — |
| Backpropagation | Runs, `W/runs/OneStep.tsx`, `UpdateArithmetic.tsx`; gradient-norm chart in `W/runs/RunCharts.tsx` | Gradient norm per step (`S/training/loop.py`); one replayed step (`S/training/one_step.py`) | Per-layer gradients are replayed, not shown live during a run |
| Loss functions | Runs loss chart; Microscope, `W/microscope/targets/TargetPanel.tsx`; Follow, `W/follow/PredictionReadout.tsx` | Cross-entropy per step and per target | Only cross-entropy (the classic-models design adds binary log loss) |
| GPU infrastructure | Train, device field and `W/train/MemoryEstimate.tsx`; `W/runs/WhereTimeGoes.tsx`; `docs/concepts/gpu-infrastructure.md` | Devices detected (`S/config.py`); phase timings (`S/training/timing.py`); memory estimate is calculated | — |
| GPU use and memory | `W/app/HardwareMeter.tsx`, `W/runs/Hardware.tsx` | Memory on MPS and CUDA; utilisation on CUDA via `nvidia-smi` (`S/hardware.py`) | **GPU busy is never measured on a Mac** (`_mps_gpu` returns `None`; the screen says so) |
| Inference | Explore, `W/explore/StepThrough.tsx`, `InferenceView.tsx`; Chat, `W/chat/ReplyWalkthrough.tsx` | Live generation (`S/model/sampling.py`), KV-cache race timed | — |
| Training and validation loss | Runs, `W/runs/RunCharts.tsx` | Both, live (`S/training/loop.py`) | — |
| Architecture | Microscope, `W/microscope/architecture/ArchitectureMap.tsx`; Train, `TrainingDiagrams.tsx` | Built from the checkpoint's tensors | — |
| Token predictions | Explore, `W/explore/OddsPanel.tsx`; Chat, `W/chat/CandidatesPanel.tsx` | From a checkpoint | — |
| Tokens per second | `W/runs/RunCharts.tsx`, `Hardware.tsx` | Training throughput per step | **Generation tokens per second not shown**; `S/chat/measurements.py` has the token count and wall time |
| Learning rate and batch size | Train, `TrainForm.tsx`, `ControlAdvice.tsx`; Runs, learning-rate chart | Recorded learning rate per step (`S/training/schedule.py`) | **No schedule preview before Start** |
| Generated text as it learns | Runs, `W/runs/SampleViewer.tsx` | One sample per evaluation, fixed seed | — |

## Gaps designed here

**What the person will see and do.** (1) Chat's measurements show **tokens per second** for the later tokens, with how it was calculated. (2) The Train form draws the learning-rate schedule for the chosen steps, warm-up and rate before Start, labelled "calculated from these settings". (3) On a Mac, Hardware keeps "GPU busy: not measured" unless a source is verified (below).

**What they will learn.** Decode throughput versus time to first token; warm-up and decay.

**What is real and measured.** (1) is measured (`generated_tokens − 1` over `later_tokens_wall_ms`). (2) is calculated by the same `S/training/schedule.py` function the run uses, served by a new read-only route, so preview and run cannot disagree. (3) macOS reports GPU activity through `ioreg` accelerator statistics without administrator rights; to verify before building. If unverified, nothing changes.

**How it is done in real work.** PyTorch `torch.mps` documentation; Apple's `powermetrics` manual page (needs `sudo`, so not used); both to verify before building.

**What will be built.** Server: `GET /api/schedule/preview` with tests matching `schedule.py` step by step; `tokens_per_second` in `chat/measurements.py` with a test. Web: chart in `TrainForm`, figure in `InferenceMeasurements.tsx`, with Vitest. Option (3) only after a verified probe.

## (b) Guides reachability

**What exists.** `web/src/features/guides/catalogue.ts` includes `README.md`, `CONTRIBUTING.md`, `THIRD-PARTY.md` and `docs/**/*.md` except `docs/superpowers/**`. `catalogue.test.ts` already fails when one of those files is missing from `guideCatalogue.json`. All 77 reader files under `docs/` are listed today. `server/tests/test_docs.py` checks links, screenshots and the glossary, not reachability.

**Not reachable as guides today** (outside `docs/`): `exercises/README.md` and the twelve `exercises/*/HINTS.md` (not reachable at all); `runtime/chat_tuning/README.md` and `runtime/chat_tuning_device/README.md` (not reachable); `examples/README.md`, `examples/standard_tools/README.md`, `examples/embeddings/README.md`, `examples/embeddings/minilm/README.md`, `examples/data_tools/{spark,delta,mlflow}/README.md`, `runtime/recorder/README.md` (source view only, not in the guide list or search).

**What will be built.** A file `docs/reader-files.json` declaring `include` globs (`README.md`, `CONTRIBUTING.md`, `THIRD-PARTY.md`, `docs/**/*.md`, `examples/**/README.md`, `exercises/**/*.md`, `runtime/**/README.md`) and `exclude` entries each with a reason (`docs/superpowers/**`: design and hand-over records; `AGENTS.md`: instructions for coding agents; `.beads/**`, `.agents/**`: tool files). A new test in `server/tests/test_docs.py` lists tracked Markdown with `git ls-files`, fails if a file is neither included nor excluded, and fails if an included file is missing from `guideCatalogue.json`. Vite needs literal globs, so `catalogue.ts` keeps its own list and the web test checks it equals `reader-files.json`. Then the files above get catalogue entries.

## Out of scope

`docs/CURRENT-STATE.md` itself; browser verification of the table.

## Risks and decisions for the owner

- **Should `examples/` and `exercises/` Markdown become guides?** Recommended: yes; hints are reader material.
- **Spend effort on Mac GPU utilisation?** Recommended: only a one-hour probe; otherwise keep the honest "not measured".

## Needs the Mac's model files?

No.
