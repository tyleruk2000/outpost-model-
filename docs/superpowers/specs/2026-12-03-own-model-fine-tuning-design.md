# Own-model fine-tuning: design proposal for both model sources

Owner steering: “For the fine tune I also want to fine tune my own models”. The owner has now explicitly selected BOTH native lab-trained models and downloaded pretrained models. Both are required acceptance. The owner approved this staged design in this chat on 3 December 2026. Implementation and verification are still required. Existing authored Qwen foundation remains approved.

## What exists today

1. Native lab GPT Continue resumes an interrupted/stopped/failed run from its latest full checkpoint, restoring its original configuration, inputs and optimiser. It rejects earlier saved steps and changed immutable input evidence. It cannot select another dataset, change the objective or create a new model branch. Inspecting one in-memory update does not persist a fine-tuned model. Evidence: server/modellab/training/routes.py carry_on; training/worker.py _startable and _prepare_continuation.
2. Optional examples/standard_tools/adapt.py already applies genuine PEFT LoRA to a compatible local GPT-2 saved folder on the person's text. It accepts config.json, one model.safetensors and the original fast tokeniser, requires GPT-2 and no quantization_config, opens local-only with remote code disabled, and trains packed c_attn rank-4 LoRA on CPU. It writes a new output directory, original tokeniser, adapter and split/metrics/base identity; verifies unchanged frozen weights and changed adapter values. This is continued prose next-token training, not answer-only chat SFT. At least two distinct nonempty UTF-8 .txt/.md files are required. Prior base-training overlap is checked where provenance exists, otherwise reported unknown. inspect_saved.py can reopen the exact base plus adapter. This is a CLI example, separate from app runs/serving/checkpoints; it is not an arbitrary pretrained-model importer.
3. Accepted original Qwen3 pilot is one exact Qwen3-0.6B revision/FP32 q-v LoRA recipe on tested CPU/MPS. The product lesson has not yet been built. Its template, label boundaries, target modules, device/dtype and resume checks cannot be safely generalised merely by changing a model path.
4. Existing Ollama quantised inference artifacts are not interchangeable with these training bundles. The implemented recipes require original compatible safetensors weights/config/tokeniser. Do not present importing a GGUF/Ollama tag as a supported training path. A generic dequantisation or QLoRA backend would be a separate capability with its own implementation and evidence.

## Concrete first slices

### A. Fine-tune a model trained in this lab

Required native-model branch. Select an eligible local checkpoint, show its actual architecture/tokeniser/source and choose a new ready text dataset. Keep the parent's exact vocabulary and IDs: fitting a new tokeniser silently would change what every embedding/output row means. Preview unknown-token and context limitations, especially character/word tokenisers on new text.

Create a new child run with copied verified parent weights, fresh optimiser/cursor and an explicit continued-prose objective. The parent's full training state and history remain untouched. A child step 0 is the selected parent's weights, not new random initialisation and not an exact-resume claim. Train under the existing queue, save new checkpoints and compare parent/child on the same held-back text and fixed prompts, with real changed-weight evidence. Start with full-weight native GPT adaptation; separate LoRA/merge/quantisation work remains lab-036.1. Answer-only SFT can follow a separately specified labelled-row objective.

Trade-off: fastest useful product path with current model internals and inspectability, but tiny trained models retain their vocabulary/capacity limits and are not automatically instruction-following models.

### B. Fine-tune a compatible pretrained model already stored locally

Required downloaded-model branch. Start with an explicit architecture allowlist, not arbitrary AutoModel support. The first product candidate is the proven Qwen3-0.6B architecture and bounded recipe; a same-architecture custom checkpoint needs its own admitted content identity, licence/provenance, exact tokeniser/template validation, real device/resource eligibility and holdout evidence. Use operator-configured local sources and lab-owned immutable verified copies; browser actions select opaque admitted IDs, never unrestricted paths or remote code.

Alternatively first surface the already working local GPT-2 CLI workflow with truthful compatibility checks; turning it into product runs still needs lifecycle, checkpoint, isolation and teaching integration. Do not claim the Qwen adapter can attach to GPT-2 or vice versa.

Trade-off: useful pretrained behaviour and real owned local assets, but each architecture/size/template/runtime must be supported and measured. No acquisition occurs without a separate explicit authorised action.

### C. Both, with a shared entry and separate supported recipes

Show “Start from a saved lab model” and “Use a supported local pretrained model”. Both create immutable child lineage, preserve the original, require explicit objective/data and expose matched before/after evidence. Implement A first alongside the fixed Qwen foundation, then B once the intended local model family is identified. Share asset/lineage and presentation contracts only where their semantics match; preserve separate native GPT and optional pretrained workers.

## Preservation and version identity

- New child run and new output roots only; never rewrite parent weights, optimiser, metadata or historical metrics.
- Bind parent run/step/content hash and source architecture, exact tokeniser/template/config and objective versions; new dataset split/content/privacy/consent identities; recipe/seed/runtime/device and optimiser-start policy.
- Revalidate source identity at actual open and queued start. Hold normal busy/delete/reset locks during ownership. Missing or replaced parent refuses before publication; no partial child appears ready.
- Preserve private flags through descendants and results. Existing permission to use a model is not permission to read unrelated private training files or send any content externally.
- Native latest-step continuation remains its existing distinct action. A fine-tuning child is a deliberate new experiment; fresh optimiser versus restored optimiser must be labelled correctly.
- Saved child reopen must work without trusting the mutable original path; adapters still require the exact recorded immutable base. Do not store copies of arbitrary unknown model code.
- Acceptance: real numerical update; unchanged parent hash; fixed-tokeniser encoding on new data; controlled split/overlap reporting; independently reopened child; truthful parent/child comparison; stop/resume and reset races; keyboard/390 px/both themes; no hidden generation or downloads.

## Approved staged design

Both model sources appear in one “Fine-tune a model” entry, with clearly separated supported recipes. The authored Qwen lesson remains the built-in teaching example, alongside a deliberate own-data path; completing only that example does not satisfy this extension.

1. Native GPT branch: select an existing local saved model step and an existing ready dataset. Keep the exact original tokeniser and architecture. Start a new full-weight continued-prose child run with fresh optimiser, explicit step 0, bounded settings and actual held-back parent/child comparison. Unknown-token coverage and unusable inputs are shown before Start. Never repurpose Continue.
2. Downloaded branch: admit an existing local unquantised GPT-2 compatible bundle (config, one safetensors file and its original fast tokeniser), or the supported original Qwen3-0.6B bundle. GPT-2 uses the existing proven c_attn LoRA raw-text recipe, with product isolation/lifecycle added. Qwen uses the accepted q/v LoRA recipe and bounded user-supplied reviewed single-turn chat examples, with explicit passage/question/reference or role messages, split families and answer-only masks. This gives real user-chosen training inputs to downloaded models; the fixed authored fixture alone is insufficient. Native GPT and downloaded GPT-2 raw-text paths supply notes training; Qwen chat targets supply supervised behaviour tuning. Keep these objectives visibly distinct.
3. Use new lab-owned immutable base admissions and descendant runs throughout. Show supported family, parameter/byte counts, runtime/device eligibility and tokeniser/template; reject unsupported architectures, unsafe code, sharded/quantised formats outside the initial contract and over-budget models with an actionable explanation. Actual eligibility of a custom model is measured before advertising training readiness. No downloads or owner model training are run merely to implement/verify the feature: test with disposable authored locally created GPT/GPT-2 and the existing approved Qwen bundle.
4. Add real preparation preview for user-selected text or reviewed chat rows, including exact pieces/targets, exclusions, split scope and privacy. Model and dataset selection never train. Each starts a new child only on explicit action and keeps exact base/target identity through stop/reopen/comparison. Browser JSONL upload for custom Qwen examples is a separate bounded extension to Gate 2 (the approved design proposes 1 MiB/256 total rows); it must not be slipped into the fixed-fixture contract without review.

Delivery can stage native descendants first, downloaded GPT-2 adaptation second, and Qwen custom-row preparation after its fixed lesson worker is verified. All three together provide a concrete, useful interpretation of both source types, rather than promising any model can be trained. A leaner initial release could support native GPT plus local GPT-2 own-text adaptation and leave custom Qwen rows visibly pending; closing the combined own-model scope must state that limitation explicitly if that release scope is chosen.

Root choices, not fresh user questions: new-child/fresh-optimiser policy, bounded per-recipe options, CPU-first GPT-2, same-device restored child continuation, immutable asset IDs and strict formats. The user has already chosen both origins; do not ask that again. For the approval message recommend the staged design above, call out the initial GPT/GPT-2/Qwen support boundary and distinguish notes versus labelled replies. An exact user's pretrained family is needed only to promise support beyond those boundaries. No need to reopen the approved fixed Qwen foundation or train on private owner content during development.
