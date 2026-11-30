# Task 28 current-code teaching and deferred review audit

These are current-code findings, not claims that runtime regressions have already been executed. Implementers write reproductions before corrections; each fix is independently reviewed. The original ledger and final-review-checklist.md remain the exhaustive work list.

## lab-hny.28.9: Correct chat context teaching across later turns

Static confirmation at d577b5c: ContextTokens.tsx:79, ContextBar.tsx:74/230 and context.ts:212 say last generated token is never read / none ever. It is not read by the final generation step but may be read in a later turn. Correct visible text, accessible labels and tests; inspect unread/limit label separation and clipped dropped labels at390px/both themes. generatedMarks already clamps Math.max(0,from), so do not reimplement that fix; verify a cut into generated output with regression if absent. Preserve actual token accounting.

## lab-hny.28.10: Resolve Surprise comparison identity and stale display

Static confirmation: Surprise.tsx:232-236 only checks comparison run exists, not chosen step availability/self-comparison after run/step changes. At341 it sends query.data (possibly placeholder) while direction is computed from new selection. Test delayed response and changed first/second run/step, no stale result labelled with new legend/sign; preserve exact token IDs and reproduction. Current data guard at239 protects history only, not the rendered Result. Also bundle existing lab-hny.42 validation sample only if API work independently reviewed.

## lab-hny.28.11: Correct Walkthrough flow legends for actual capabilities

Static confirmation: Walkthrough.tsx WidthKey still attributes dashed MLP-read/replaced-stream lines to missing values; flow design itself makes them dashed. Key always names position/MLP vectors even when absent. walk.ts and explain/explore.ts imply indirect order hints without considering mask disabled. ExploreView.tsx:278 says no panels above working Walkthrough. Correct claims against actual calculations/flags, explain independent width scales, verify390px flow readability. Existing original Task16 deferred findings; add meaningful flags/legend regressions.

## lab-hny.28.12: Preserve Timeline controls and checkpoint fallback meaning

Static confirmation: runs/Scrubber.tsx ownsKey uses target.matches(data-own-arrows), not ancestor for that attribute. Timeline source retains separate pinned view lists and stale missing-state concerns from ledger. inspect/timeline.py _reference immediately raises on a missing fallback candidate, and wording calls an untested candidate latest readable. Review current code for all Task10/20 entries with concrete regressions: deleted candidate fallback, one-step plural, aligned views past60steps, keyboard descendants and stale missing/reference notes. Coordinate server/frontend ownership during dispatch.

## lab-hny.28.13: Match experiment rise measurements to calibration after early failure

Static confirmation: runs/compare.ts brokenMeasureOf returns Infinity for any missing LOSS_MEASURES entry, including largest_rise/early_rise with empty steps. scripts/calibrate_experiments.py largest_rise([]) yields0.0. Explain absent observations separately from demonstrated rise and ensure UI/calibration agree under explicit existing metric contract. Write cross-contract empty/step1-failure checks; never silently claim a measured infinity.

## lab-hny.28.14: Preserve useful One step session after refused requests and bound RNG locking

Static confirmation: training/one_step.py clears global _session before _check_size; a too_many_steps rejection discards an otherwise usable kept session. GLOBAL_RNG_LOCK surrounds the complete loop even when dropout is off. First test refusal leaves existing session usable and reproducible; narrow RNG critical sections only while preserving actual CPU RNG state/dropout/concurrent training semantics. Record measured memory bounds rather than replacing with unverified claims. Original Task6 deferred items.

## lab-hny.28.15: Distinguish checkpoint damage and inferred storage failures

Static confirmation: training/loop.py:368 catches every Exception from torch.load and calls file damaged/incomplete, including permission/memory errors. training/worker.py:957 fallback says disk ran out while saving although some detection paths infer cause from free bytes. Give accurate error categories/hints without masking failures; tests cover permission/memory/damaged file and confirmed versus inferred disk failure. Review remaining Task32 hardware items (sampler failure/session time/quota) and record explicit dispositions. Keep placement/receipt/security invariants from reviewed Tasks35/30.

## Training chart explanations: measurements versus causes

Filed lab-hny.28.16. `content/explain/training.ts` currently treats a fresh model's
uniform baseline as exact, a below-baseline observation as proof of learning,
gradient spikes as surprising batches and declining attention entropy as a head
learning a particular job. These interpretations need the conditions and evidence
made explicit. Entropy measures concentration, not semantic role or answer
quality. AdamW's adaptive update is not a guarantee of gradient-scale invariance
for arbitrary changing gradients, momentum, epsilon and weight decay. Align the
help and new guides with actual formulas and observed values.

## lab-hny.28.17: Checkpoint lesson cold-cache gradient regression

The independent numeric reviewer reproduced inference-only cached parameters
because the endpoint decorator surrounds cached model loading. A subsequent
ordinary public Python model call fails when autograd tries to save those tensors.
The implementer is paused before UI/snippet work; fix and review the cold-cache
contract first. This is an executed reproduction, not just a static concern.

## lab-hny.28.18: Correct remaining Train and model-kind availability wording

Static confirmation: Experiments.tsx:373 says both use chosen tokeniser despite tokeniser-comparison experiment;411 says character selected even with no character tokeniser. DeleteRun.tsx144 calls paused run training. kinds/base.py require_ability assumes unavailable means every part switched on and uses A before arbitrary kind. Review Task4/14/15 matching minor list; correct accurate states, preserve controlled experiment defaults, keyboard focus on deletion/responsive changes and status announcements. Sampling field grouping is already explicit Training in gpt_kind.py267, so do not redo it.

## lab-hny.28.19: Keep Hub provenance and portable filenames accurate

Static confirmation: datasets/hub.py _at_revision returns unrecognised URL unchanged yet resolve later records scalar parquet_revision conversion. Cover alternate encoding/already pinned/unpinnable URLs so recorded provenance says only what actually pinned; retain fetch and checksum bounds. _wait treats long zero-padded seconds as too long; parse bounded meaningful digits. Existing Task33 conversion-between-listing failure needs clear recoverable hint. sources.py _RESERVED_NAME misses CON .txt variants. Add deterministic regressions, no live external dataset download needed. Check original Task11/33 deferred ledger and leave no invented Windows runtime claim.

## Items already corrected or requiring bounded evidence

ContextTokens.generatedMarks already clamps negative offsets with Math.max(0, from). The sampling field already declares group Training in gpt_kind.py. Retain and cover these behaviours rather than implementing duplicate fixes. Physical Windows mmap behaviour, NAS, CUDA and phone touch remain platform checks, not claims to make from Mac tests. Module splitting and redundant metadata should receive a benefit/risk ruling rather than an automatic large refactor.

## Current dispositions for older capability gaps

- Task18's generation completion flag is already implemented: chat/routes.py
  emits `ablated` on the final event; test_attribution.py verifies plain/edited,
  ID prompts and an empty edit, and test_generate_api.py checks the response shape.
  Retain this correction.
- Attribution intentionally labels the bars as the whole model even while
  showing the changed model's odds. It does not claim to recompute the bar
  decomposition after ablation. Keep that explicit distinction in the guide;
  adding a second decomposition is a later capability, not necessary to make the
  displayed calculation truthful.
- Odds are a returned top-candidate list, not a full vocabulary distribution.
  odds.ts/odds.test.ts explicitly represent absent entries as bounds (at most /
  under), not zero. Retain that truthful bounded comparison rather than
  silently expanding every response to a full vocabulary. The UI/guide must keep
  the bounds visible.
- Compare already warns that tokeniser changes make per-token losses different
  scales and explicitly says per-character run loss is not reported. Hardware
  summary mean tokens/s and Task35 phase comparisons are present. Do not infer a
  new per-character value from old saved aggregate losses; it would lack the
  original evaluated character counts. Any new character-normalised evaluation
  would need its own actual text/target accounting. Keep the existing warning,
  and do not claim the gap was implemented.

## lab-hny.28.20: Reject incomplete base and adapter weights in standard examples

Important independent reproduction: remove transformer.h.0.attn.c_attn.weight from measured base -> inspect and adapt exit0, random weight initialised. Remove lora_B.weight from saved adapter -> inspection warning then exit0. Check loading diagnostics for missing required tensors, allow normal GPT2 tied weights, test damaged copies and intact pair. Files examples/standard_tools/train.py:246 and inspect_saved.py:24.

## lab-hny.28.21: Account for known base training data in adapter validation

Important independent reproduction: adapt measured base using original a.txt,b.md; b.md becomes adapter validation though hash is in base training manifest. When known provenance exists, prevent known overlap being reported clean held-out evaluation. External unknown provenance must explicitly say held out from adapter updates only. Preserve measured separate-corpus example, whose numbers were valid. adapt.py:39.

## lab-hny.28.22: Verify saved scratch tokeniser identity on reload

Important: swapping R/T vocabulary IDs in saved scratch tokenizer preserves IDset and passes loader; inspection reports R53 although training usedR51. Save exact tokenizer identity in scratch provenance and validate own saved output; later adapter fingerprint alone starts after substitution and cannot recover original. Keep external checkpoints usable with clearly stated exact-tokenizer prerequisite. train.py:238/253.

## lab-hny.28.23: Publish standalone outputs without blocking retry after failed save

Important independent simulated tokenizer-write failure exits2 but leaves config/generation/model files atfinaloutput, causing retry refusal. Both train/adapt writers affected. Stage complete output or clean only incomplete directory created bythis invocation; preserve pre-existing/concurrent outputs. Test failure, retry and collision protection. train.py:289,adapt.py:69.

## lab-hny.28.24: Give actionable nonfinite-loss recovery in standard tools

Minor: losses advise choosing smaller learning rate but CLI has no learning-rate argument. Identify relevant script setting or expose/test supported CLI option; no misleading recovery instruction. train.py:148, CLI49.

## lab-hny.28.26: Keep the learner’s chosen run stable during background updates

Important: CheckpointLesson.tsx129 derives automatic run on each runs refresh while chosen=null. New training run saving firstcheckpoint silently changes Experiment key, loses prompt/result. Pin accepted selection while available; test background newcheckpoint during typing/comparison, clear unavailable choice honestly.

## lab-hny.28.27: Reconcile removed lesson checkpoint before submitting or showing result

Important: CheckpointLesson.tsx80 retains deleted snapshot in state. Independent React reproduction: visible selectedstep2 while Calculate submitsstep3. Reconcile available steps and clear old measured result, test removal during pending request and existing result.

## lab-hny.28.28: Make measured token leading spaces visible in the reader

Important: tokens.md47-49 bare inline-code leading whitespace collapses; independent390pxChromium shows the/k for IDs260/321, firstspacewidth0. Quote strings or use explicitly explained visible space marker; verify rendered token pieces still match measured output, not merely sourceDOM text.

## lab-hny.28.29: Use one consistent definition of weighted sum in the neuron lesson

Minor: LearningPath.tsx22 opening diagram includesbias in weighted sum, whereas actual lesson separates sumproducts/bias. Align wording with measured calculation and glossary draft; do not alter numerical values.

## lab-hny.28.30: Offer an actionable first-checkpoint empty state for stopped runs

Minor: CheckpointLesson.tsx144 tells failed/stopped zero-checkpoint runs to watch for firstsave although no work will happen withoutaction. Distinguish active/queued versus terminal and link to start another run. Test states.

## lab-hny.28.31–32: Checkpoint UI round2

Independent review found cached run-list errors unmounted the experiment, losing the selected run/prompt; terminal wording inferred no past saves from no currently available weights. Original implementer fixed both. Scoped round2 review approved, focused33 tests/typecheck passed. The separate LearningPath collection issue belongs to .28.34.

## lab-hny.28.33–35: Guides independent review

- .33: Actual built390px source reader put lines1–12 at the same vertical position, pane364px with scrollwidth33,554,430px. Inline-block rows hold their own newline. Use block rows and verify consecutive vertical positions and anchored range visibility.
- .34: Isolated LearningPath collection fails Denied ID docs/glossary.md?raw after Vite fs.allow narrowed. Explicitly allow known required files, retain unlisted dev-file denial, verify cold/warm test loading.
- .35: localScreen recognises exact top-level nav only, making API/v1 and nested real screen links inert. Preserve same-origin ordinary API anchors versus router screen links, alternate-origin mapping/query/hash, reject unknown paths.

Original Guides implementer assigned fix round1. Licence conflict .25 remains distinct; no new approval inferred. Reviewer confirmed local asset/source catalogue, lazy Mermaid and no ELK/CoSE in production maps.

## Additional current-code dispositions

- Task2 optional-setting schema: GPT.validate currently accepts omitted snapshot_interval, sampling and the two location IDs for backwards compatibility, alongside omitted switches (gpt_kind.py:837ff). A generic optional schema field would refactor working metadata, not fix an observed validation defect. Retain the explicit compatibility list for this completion; future model-kind schema work can generalise it with a concrete consumer.
- Task10 kind-neutral early shape check: timeline._check_shape already checks n_layer/n_head only when integer settings exist and documents deferred adapter checking when absent (timeline.py:198ff). Do not replace this with GPT-only requirements. The controls audit should retain this contract while fixing actual fallback defects.
- PartD Explore now owns only Surprise/neurons entries in content/explain/explore.ts as well as its original files. The later controls agent owns the other entries; preserve these new measured-validation/firing-rate descriptions.

## lab-hny.28.36–39: Reader fact-check corrections

Independent reader review verified real scratch/LoRA measurements and the attribution/Surprise arithmetic, then requested four corrections: three training documents plus one held out (not four training; no broad learning inference from a repetitive sample); SSH-tunnel access distinct from direct network-mode API access; One step can load a full checkpoint from a connected named weights location; character-tokeniser scanning becomes asynchronous above50million training characters. Original author corrected all four, including root glossary API entry. Scoped round1 approved, no new breakage;21 documentation and18 Guides tests passed. Browser screenshots/journeys remain separately tracked PartD work.
