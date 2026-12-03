# Fine-tune a local chat model and see what changed

Approved by the owner, 3 December 2026, including the separate original training-model download (call_18267285820d4a678fdcd69624bf44ac). The agreed order is to finish teaching the existing app, then build chat-model fine-tuning, then compare training with retrieval over the owner's selected notes. The choices below are proposed for that second step. This document records design and asset metadata only.

## Proposed first release at a glance

The question is **can a small existing model learn to give better answers from a supplied passage?**
The lesson compares its actual answers before and after a small, real training run.
A failed improvement is still a valid measured result.

```mermaid
flowchart LR
  B["Existing Qwen3 model: frozen weights"] --> P["Answer before tuning"]
  B --> A["Add a small trainable adapter"]
  D["Training examples: passage, question, reference answer"] --> A
  A --> U["Real updates to adapter weights"]
  U --> T["Answer after tuning"]
  Q["Same held-back question and passage"] --> P
  Q --> T
  U --> X["Verified merged export for local Ollama"]
```

This is a conceptual flow. Each running experiment must fill its readers with
its actual sources, saved weights, target tokens, calculations and replies.

| First release | Later, with separate measurements |
| --- | --- |
| One explicitly chosen Qwen3-0.6B training checkpoint | More model families and remote CUDA |
| Answer-only low-rank tuning (LoRA) | Updating all weights; matched quantisation comparisons |
| CPU reference and verified Mac GPU execution | Advertised hardware without a real test remains unavailable |
| Real target mask, captured update, saved resume and held-back replies | Broad pretrained-model activation inspection |
| Matched float base/tuned export tested in isolated offline Ollama | Adoption in live Outpost |
| Authored example and bounded local example import | Continued prose training on versioned notes, then comparison with RAG |

**Assets:** the original training model is a separate 1.52 GB bundle. The installed
Ollama version is an inference package and does not replace it. Preparing or
downloading assets must be a deliberate action with source, size and licence shown.

**Staging proposal:** use the completed single-model RAG experiment to motivate this
teaching lab. Keep the older two-model Outpost comparison open as its own milestone;
this lab makes no claim about adopting a better model in live Outpost.

**Status:** independently reviewed with corrections and explicitly approved. Start with
the authored eligibility pilot and verified nine-file model acquisition. Later delivery
gates remain binding; approval is not evidence that a device or export works.

## Delivery gates and review corrections

Deliver in three verifiable increments. They share one design, but an unverified
later capability stays unavailable rather than being advertised early.

1. **Eligibility pilot:** prepare explicitly chosen assets, open the untouched
   model in FP32, and run four actual CPU updates and four actual MPS updates on
   authored examples. Record device, memory, duration, target correctness and
   fresh-process resume. A device that fails its test stays unavailable.
2. **Adapter lesson:** expose the verified device path, source/target diagrams,
   frozen versus trainable weights, captured update and independently reopened
   base/tuned held-back replies. Preserve failures as outcomes. The hand-written
   Tiny/GPT-2 full model-tree comparison remains a separate open requirement.
3. **Export lesson:** verify canonical base and merged artifacts, then conversion,
   prompt/template/ID parity and actual isolated Ollama chat. Export approval is
   earned by these checks; completing training alone does not earn it.

Before implementation, resolve the following details identified in independent
review into the worker contract and tests:

- **Exact answers and targets.** The pinned template may normalise leading
  newlines in an assistant answer. Either reject such rows or show and record
  the normalised target before admitting it. Check the generation prefix and
  exact assistant suffix, its end marker and trailing newline. Verify the first
  predicted answer position against the shifted labels; do not shift twice.
  Inspect the pinned stop IDs and explicitly freeze sampling and stopping rather
  than inheriting generation defaults. Treat IDs as verified asset metadata.
- **Comparable artifacts.** Load untouched and tuned branches through the same
  checked FP32 path. Save the untouched canonical base through the same native
  load/save route as the merged artifact before conversion. Record tied weights
  and serialised duplicates so a loader difference cannot masquerade as tuning.
- **Prompt proof.** Check whether the pinned Ollama runtime exposes actual rendered
  prompt bytes through its debug-render facility. If available, record them and
  compare with the intended template; verify corresponding token IDs separately
  with the pinned llama.cpp reader. Then run the actual chat endpoint. Debug
  rendering, tokenisation and generation are three distinct observations. Never
  infer inaccessible bytes or IDs from a matching count.
- **Worker boundary.** A clean subprocess environment is not an operating-system
  isolation boundary. The first worker runs trusted fixed code, never arbitrary
  uploaded Python or remote model code. Specify and test filesystem roots,
  inherited credentials, network restrictions and the supervisor's enforcement
  on Mac before calling it isolated. Reuse the verified guarded loopback service
  pattern for the disposable Ollama test; do not bind or reconfigure live Outpost.
- **Resume proof.** Bind optimiser entries to stable adapter parameter names and
  shapes. Compare several non-zero states after updates, the next admitted
  example, shifted targets, loss and subsequent parameters against an uninterrupted
  run. A freshly initialised zero-moment state cannot demonstrate resume parity.

Approving this design also explicitly approves the proposed sequencing change:
the completed single-model practical RAG evidence can motivate the tuning pilot,
while Phase 5A's actual two-model Outpost comparison stays open. No result from this
pilot closes that comparison or authorises live adoption.

### Privacy, measurements and bounded jobs

Imported JSON Lines are private by default. Permission to connect to a server and permission to use private content are separate gates; a privacy checkbox alone does not authorise network access. Reuse the existing privacy gate for
preview, Start, Continue, saved text/target inspection, evaluations and exports;
a route or download must not bypass admission. Retain lineage from private
examples to adapters, merged weights and generated replies. Export warns that
learned weights may repeat source material, and requires the corresponding
explicit action. Never include private example text in ordinary logs, URLs or
external requests. The authored demonstration is separately labelled public.

Collect MPS allocation readings inside the training child that owns the model;
parent-process accelerator counters cannot measure its tensors. Pin the full
AdamW recipe (betas, epsilon, weight decay, clipping, scheduler and dtype), disable
the inference cache during training, and include these settings in resume and
reproduction checks. Validation, generation, merge, conversion and import each
need their own supervisor deadlines, admitted row/token/byte limits and measured
resource scope. The training timeout does not bound later jobs. Freeze these
limits before each pilot and report stopped or unavailable outcomes honestly.

### Notes-comparison coverage

Use factual families that are old, changed, absent and held out, and record which
source edition each arm was actually eligible to read or train on. If the prose
recipe updates adapters, call it **adapter-based continued pretraining**, not a
full-weight update. A 40-update, 128-position pilot tests a bounded recipe; it
cannot establish coverage of an imported notes collection. Report actual tokens,
source spans and passes seen. Keep the proposed local JSONL import as a later
increment of the first release if the authored end-to-end lesson is not yet
verified; neither mode may quietly invent a successful training outcome.

## The first useful experiment

A learner has a small chat model giving inconsistent field-station answers. They want it to read the supplied passage, give the requested short answer and point to supporting text, or say when the answer is missing. The existing practical RAG trial showed both behaviours on real runs. One question-only reply invented a one-second wait and three context-bearing arms correctly said ten minutes. In another case the correct passage reached Qwen and it still gave a wrong immediate-release answer. This supplies a reason to test reply behaviour under fixed evidence. It supplies no outcome for a new training run. Reserve the published practice questions as a separate regression set if they are used at all. [Practical RAG evidence](../handoff/2026-12-02-practical-rag.md)

Create a separate authored fixture of labelled question, passage and reply examples in related source families. Example concept for the lesson is the Falcon note, which says there are three servers. A grounded reference reply might be “Falcon has 3 servers [1].” The fixture is labelled authored. The displayed answer from each arm is its own saved generation. Measure whether tuned replies keep the requested shape, copy the supported value and marker, and abstain when a needed fact is absent or the entity is wrong. Use separate source and question families for training, validation and final checks. Keep fixed final cases unavailable to optimiser updates, run selection and preset adjustment. Count answer formatting, factual support, citation membership, support for the cited claim and abstention separately. Store incomplete, wrong, timed-out and stopped replies with their own statuses. Permit exact fixture checks plus an explicitly reviewable rubric for semantics. A successful release is a reproducible experiment even if the tuned model does worse.

The smallest useful first release is one trainable Qwen3-0.6B family, one single-turn answer-only task, a real low-rank adapter, saved before/after evaluations and an independently reopened and compatible offline Ollama export. Offer a bounded local JSON Lines import with the same schema and preflight as the authored example. Proposed limits are 1 MiB per upload and 256 rows across all splits. Preview included and excluded rows before the learner starts. General model selection, full-weight comparison, the low-precision comparison and training over note prose are separate deliverables with evidence requirements below. A repeatable CPU run and a real native Mac GPU run are both acceptance items for advertised CPU and MPS support. Future CUDA uses a separately verified real device and environment.

## Approaches

| Approach | What it buys and costs |
| --- | --- |
| Start with low-rank tuning in PyTorch and PEFT | Reuses the staged repository tools, retains the base bytes, keeps the optimiser and saved state small, and gives a concrete merge calculation. Activations and the base still consume memory. Recommended. |
| Start by updating every weight in the same PyTorch model | Teaches the other branch with identical source examples, tokeniser and objectives. A full FP32 AdamW run adds gradients and two moments for all trainable parameters and copies gigabytes at each full save. Include it after a memory, time and storage pilot. |
| Start with Apple MLX LM | Native Apple Silicon fine-tuning supports LoRA and full updates. It would add a second model/optimiser stack, platform-only recipe and new resume/export proof. Keep it available as a later alternative if the common PyTorch device path proves insufficient. [MLX LM upstream](https://github.com/ml-explore/mlx-lm) · [MIT licence](https://github.com/ml-explore/mlx-lm/blob/main/LICENSE) |

The existing scratch GPT and standard-tools scratch GPT-2 teach model construction and raw-text LoRA already. The full lineage lesson in lab-036.1 still calls for the hand-written model tree and matched full, adapter, merge and quantised variants. Keep those completion criteria visible. The existing Tiny and encoder lessons remain available with their original objectives.

## Assets and local boundary

At reconnaissance, System Profiler reports Apple M2 Max and 32 GB unified memory. The repo volume reports about 57 GiB available. The Homebrew Ollama binary resolves to 0.40.16. The curated current qwen3:0.6b local manifest hashes to `6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f` and declares a 522,640,096-byte weight blob whose size matches that entry. The prior practical RAG run verified the same hash in a separate offline store. The reconnaissance read found no files for the original checkpoint in the default Hugging Face Hub cache and no llama.cpp executables on PATH. Recheck any explicitly supplied local bundle independently. The stock inference package supplies a real historical behaviour control. Produce a matched comparison base by opening and converting the same original training checkpoint used by the new run.

Propose the official Apache-2.0 Qwen/Qwen3-0.6B chat checkpoint at `c1899de289a04d12100db370d81485cdf75e47ca`. The allowlist is `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `LICENSE` and `README.md`. These nine artifacts total 1,519,207,673 bytes (1.52 GB, about 1.41 GiB) before any transport overhead. The upstream metadata lists the 1,503,300,328-byte weights with SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` and tokenizer.json with SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`. Pin the other files by published Git blob identity and save content SHA-256s in the verified receipt. [Pinned files and Apache-2.0 licence](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Official file metadata](https://huggingface.co/api/models/Qwen/Qwen3-0.6B?blobs=true)

Reuse the installed standard-tools package set as the first compatibility candidate. Metadata shows PyTorch 2.15.0, Transformers 4.57.6, Tokenizers 0.22.2, PEFT 0.18.1 and safetensors 0.8.0. Transformers, Tokenizers, PEFT and safetensors use Apache-2.0. PyTorch's installed wheel carries its BSD and bundled notices. Recheck the exact distribution notices before any packaging change. The pinned Transformers implementation supports Qwen3. Use the architecture's native tokenizer, loss, eager attention, and named weights in the optional process. The llama.cpp converter release v1.1.0 (MIT) has an explicit Qwen3 conversion entry and is a candidate for the local export tool lock. The planning pass verifies source support. Resolve the build commit, binary dependencies, exact download sizes and checksums before offering it in the UI. [Transformers Qwen3 source](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3/modeling_qwen3.py) · [Transformers licence](https://github.com/huggingface/transformers/blob/v4.57.6/LICENSE) · [PEFT licence](https://github.com/huggingface/peft/blob/v0.18.1/LICENSE) · [Qwen3 converter](https://github.com/ggml-org/llama.cpp/blob/v1.1.0/conversion/qwen.py) · [Converter licence](https://github.com/ggml-org/llama.cpp/blob/v1.1.0/LICENSE)

Start with a passive local readiness view and **Use a verified local copy** as an explicit action. Offer **Download the training model** only with exact source/revision, byte total, licence, destination and progress linked to Downloads and tasks. If missing, **Prepare training tools** and **Prepare export tools** are separate explicit actions with their own pinned file list and size. Fixed presets select the curated URL and platform lock. Use the bounded package installer/downloader and resumable staging patterns, verify under checked roots and publish an immutable receipt last. Status, navigation, preview, Start and resume make local reads only. Train accepts lab-owned IDs for verified sources and fixed settings, uses local-file Transformers with remote code disabled, and starts an offline supervised process with no host secrets. The native worker receives only the admitted dataset/receipt and private job folder. The fixed local Ollama smoke test uses a disposable lab-owned store and temporary guarded loopback service. Outpost stays on its existing offline Ollama connection. Bringing the exported model into any live system needs its own explicit action and approval.

## A run a beginner can follow

**Learn** shows the one example as source passage → messages → pieces worth predicting → update → saved model → held-back reply. Select any stage to show what enters, where the number comes from and which stage consumes it. Show the frozen base before Start when available, and distinguish missing training assets or evidence. **Explore** shows a branch from base to trained adapter, optional merged weights and verified export. Select a saved example, update or variant and carry it across modes and refreshes. **Inspect** offers exact source and target records, table values, code and local terminal reproduction. Show row roles, positions, selected token IDs, valid-label count, each target probability and per-token negative log probability. The matching mean is calculated over the saved contributing tokens. Show one captured parameter coordinate before/gradient/after and same-input odds before/after. Where a merge display reconstructs one element of the saved low-rank matrices, identify it as a reconstruction and show the stored merged value alongside it. Use the existing instructional components, visual tokens, keyboard selection, reduced-motion and narrow contained tables. Opening a saved example, selecting a node and changing reading depth never trains, evaluates or generates a new result.

The first chat recipe takes a single system instruction (optional), one user message and one assistant reply per row. Keep stable example/family IDs and logical hashes. Use the pinned chat template, in the documented no-thinking generation mode. Render and tokenize the exact generation prefix and the complete example with the same tokeniser, with no extra special IDs. Verify prefix bytes, token-boundary alignment and exact prefix IDs before accepting any mask. Require one assistant reply span and one real turn terminator. Mask prefix, wrapper, trailing separator and padding. Score the reply and its terminator. Reject rows with overlength, special-role injection, a missing/ambiguous boundary or no valid targets, and report why. Show input position vs shifted target position explicitly. Test punctuation, leading whitespace, Unicode, empty outputs and wrapper/terminator edges against the actual assets. The upstream template has no `generation` block for automatic assistant masking. The adapter learning loop uses exactly one causal shift from the library. [Pinned upstream template](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json) · [Transformers loss implementation](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/loss/loss_utils.py)

Reuse the standard-tools isolated environment, local path and bundle checks and PEFT save/reopen pattern. Its existing GPT-2 loader, packed `c_attn` target and raw-text windows are GPT-2-specific. Use the MiniLM examples and `server/modellab/training/minilm_{input,loop,saved}.py` as the contract for a response-schema-checked optional child, exact checkpoint publication and run admission. Keep the handwritten teaching code in the core. Use the model-kind capability system, shared RunStore, training queue, Tasks, EventBus, hardware sampling and archive/delete/reset references where compatible. The Coding laboratory's editable process has a fixed bounded offline CPU sandbox with no host model or data mount. Keep that contract. Link to readable code and a local command invoking the same fixed trainer and evaluator. Reuse saved-model comparison and Knowledge answer evidence presentations for verified exact-arm differences. Dedicated inspection need only capture an allowlisted row/slice. Broad pretrained activation overlays and automated remote probing are outside this slice.

Start with FP32 on CPU and a native FP32 MPS pilot, and disable device fallback. Proposed first LoRA settings are q_proj and v_proj across 28 blocks, rank 8, alpha 16, zero adapter dropout, AdamW with a single example per update, a sequence cap of 128 token positions, learning rate 0.0002, seed 0 and at most 40 updates. Use the same frozen example order across matched optimiser comparisons. Record final settings after the resource pilot and before inspecting validation or final outcomes. Start admission with a four-step pilot, bounded to ten minutes at a deliberately generous process ceiling, four CPU threads, 8 GiB sampled process RSS as a LoRA stop threshold and native-device allocation readings where available. Proposed MPS driver-allocation stop threshold is 12 GiB. Report missing device readings and keep the process threshold and deadline active. Use a 30-minute cap for a subsequent teaching run. Check pressure and current accelerator working set with the shared hardware helpers, and give requested and measured scopes separately. Calculate disk admission from the exact live artifact inventory and planned simultaneous writes, including canonical untouched and merged FP32 parents, both F16 GGUF files, temporary converter outputs, isolated Ollama store copies, checkpoints and an unspent cleanup reserve. A 12 GiB allowance is not sufficient evidence: an illustrative simultaneous plan can already consume about 11.71 GiB before its reserve. Refuse a plan whose calculated headroom is unavailable, or explicitly stage fewer retained derivatives without deleting any owner artifact. Hard deadlines remain in the supervisor. Sampled thresholds describe the checks; they do not bound instantaneous memory. No duration promise before the real pilot.

A planned rank-8 adapter of these two projections has 1,146,880 trainable elements from the specified layer count and dimensions, about 4.59 MB at FP32 before metadata. From the Qwen configuration with tied input/output embeddings, about 596 million unique parameters is the expected order. The published safetensors inventory counts 751,632,384 serialized elements. Count the actual opened weights rather than displaying either estimate as run evidence. An FP32 all-weight AdamW run has about 9.54 GB of raw parameter, gradient and two moment tensor bytes before activations, temporary buffers and framework overhead. A full same-dtype checkpoint that includes weights and two moments is about 7.15 GB before container overhead. Use an independently measured full-weight pilot and separate larger admission budget before enabling that branch. [Pinned Qwen config](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [PyTorch MPS](https://docs.pytorch.org/docs/2.15/notes/mps.html)

Record model, tokenizer, chat-template and objective identities, dataset and split hashes, all settings, backend/dtype/thread revisions, completed-step/cursor, optimiser and relevant random states, trainable tensor names and before/after immutable identities. Store exact resume sections using validated safetensors and checked metadata, writing complete checkpoints atomically. Validate checkpoint step, lineage and the pinned base before Continue. Require bitwise parity on the same CPU/runtime for uninterrupted versus interrupted runs, using same next example, labels, loss, AdamW state and subsequent weights. Require reopen and same-device replay on MPS. Declare tolerance before testing, compare exact equality as well as numerical agreement and show the achieved validation mode. PyTorch documents scope limits across devices, versions and platforms. Capture sample timing, measured input/target counts, peak sampled child RSS, separate device samples, bytes for exact saved artifacts and the overall interval. Report retries and failures. [PyTorch reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

## Offline export and quality acceptance

Open verified base and trained adapter in an independent local FP32 process. Save a separate PEFT-merged artifact with base, adapter and exact configuration hashes. Compare same fixed IDs with dropout disabled across unmerged and merged FP32; propose maximum absolute logit difference `1e-3`, mean `1e-4`, and compare best-ID disagreements with an explicit tie check. Freeze acceptance thresholds and fixtures before scoring. Compare separately with matched base, including final answer-only loss and generated replies. Hold prompt bytes, template, split, context and decoding settings the same inside each weight comparison.

Convert both the canonical untouched and merged FP32 saved inputs to F16 GGUF with the same pinned converter. Verify token ID sequences and decoded pieces on fixed complete message fixtures, including Unicode, whitespace and role stops. Match the equivalent Ollama Go template bytes to the supported upstream no-thinking scope. GGUF conversion and template rendering are distinct acceptance gates. Check actual rendered inputs and tokenisation through the accessible runtimes. Where Ollama exposes only counts and template/response metadata, present those observations as such. A parity claim cannot substitute a token count for full token IDs or infer prompt bytes that the runtime did not expose. Compare converter inputs and float GGUF reference logits on both sides of each transformation using a declared float tolerance, then independently run the exact GGUF and template in a fresh isolated Ollama process. Record import/tag/blob version, actual response, settings, stopping, timing and any unavailable evidence. Only publish **Verified for Ollama** after the intended artifact and tested chat path pass. The historical custom-tokeniser GPT experiment matched fixed ID inputs but failed original-text parity for one case per tokeniser. The local release should keep that acceptance lesson. [Official Qwen llama.cpp guidance](https://github.com/QwenLM/Qwen3/blob/main/docs/source/run_locally/llama.cpp.md) · [Ollama GGUF import](https://docs.ollama.com/import) · [Ollama templates](https://docs.ollama.com/modelfile) · [Prior export experiment](../../export-for-ollama.md)

The model-tree comparison adds a same-source full fine-tune and Q4_K_M GGUFs from both float branches using the same pinned quantiser. Report float-versus-quantised logit or probability drift where available, weight/adapter and inference footprint with method, and the true paired output/rubric changes. Reuse the same declared conditions to keep storage and quantisation differences visible. Match the base and tuned GGUF precision and runtime before interpreting a training effect. Add docs, glossary, a real CLI replay and browser coverage on the installed authored fixture, including cancellation/restart, unavailable states, keyboard and 390 px on both themes. Keep the record of the actual open-model run for release review. Exercise genuine training, reload, export and generation with the pinned Qwen and Ollama assets in addition to tiny optional plumbing tests.

Phase 5A's two-model matched, actual isolated Outpost comparison is still open. The practical single-model baseline provides an observed teaching question. This proposal would use that evidence to proceed with the first teaching slice while keeping the two-model prerequisite for the prior Outpost adoption/comparison claim. Confirm that staging choice with the owner because the old plan sequences Phase 5A before tuning. If a second model must be prepared for that separate experiment, show a pinned, bounded explicit install action.

## Notes experiment after tuning

Lab-djc.3 already has bounded ZIP selection and a changed-note lesson. Extend the proven import into a versioned, intentionally selected notes corpus with nested hierarchy, parent/page IDs where supplied, duplicate/renamed editions, file and attachment inventory, extracted/cleaned preview, split/family lineage, and precise notes selected for each branch. Use the checked upload/ZIP child reader, source records and dataset build lineage, plus the Knowledge immutable snapshot and revision checks. Each reimport has a new version. Source bytes can be used to prepare training records and search chunks in separate explicit operations. Importing an export is manual and local.

Lab-djc.4 needs four actual arms on one selected immutable source and fixed questions. Use a scratch language model trained from random weights, the pinned unchanged pretrained chat checkpoint alone, that same pretrained checkpoint after continued next-token training on the notes' prose, and the unchanged checkpoint given the actual retrieved passages. This needs a second training recipe sharing the verified loader, checkpoints, runtime and finish/evaluate pipeline above. Continued pretraining has shifted prose-token targets; its records carry note and character-span IDs, document boundary rules, and train/held-out scope. Keep any supervised QA arm separately labelled and give it its own answer-only targets. A change in weights, a temporary context change, and the difference between scratch and pretrained starting points each have their own row in the comparison. Use same base/tokeniser/template/precision/runtime where the three related arms allow it. Compare scratch on its documented supported prompting and actual vocabulary. Distinguish factual recall of notes seen in training from changed wording and unseen facts. Test abstention, answer support and citations independently. The learner can select one question and trace actual prepared IDs, weight/checkpoint identity, the retrieved passages, the exact assembled prompt and each saved reply. Emphasise tests on authored disposable notes before any use of the owner's selected data.

Relevant source and status are recorded in [the connected later labs plan](../plans/2026-11-30-connected-later-labs.md), [the reconciliation ledger](../handoff/2026-12-02-backlog-reconciliation.md), [Knowledge-base lab design](2026-12-01-knowledge-base-lab-design.md), [standard-tools guide](../../standard-tools.md) and [coding runner design](2026-12-02-main-page-coding-runner-design.md).
