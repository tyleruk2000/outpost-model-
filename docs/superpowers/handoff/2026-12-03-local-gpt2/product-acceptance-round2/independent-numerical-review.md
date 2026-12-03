# Round2 partial actual numerical audit

Read-only actual evidence audit of workspace `/private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/modellab-gpt2-acceptance-axrlwnd5`, source `74639af3dfab0cdcd41a58f2025ee68ed0a869f853bf0ae9db2725a6520d6e18`. No model import/allocation, server, process inspection or training by reviewer. Script `/private/tmp/audit_gpt2_round2_partial.py`; full raw tensor/metadata/hash evidence `/private/tmp/gpt2-round2-partial-numerical-audit.json`.

Completed development run `3bf40cbe96c7` status is finished at3. Its four committed states0..3 have valid canonical publication/index revision hashes, exact checkpoint SHA256/length matches, bounded raw tensor shape/offset layouts and metadata matching the run's immutable identity. Numerical sample cursor is step×4. All named adapter, optimiser and RNG tensors are recorded independently from raw bytes.

Step0 LoRA B is exactly zero and optimiser state is empty. All128 adapter scalars at the first update satisfy independent AdamW reconstruction from the saved first/second moments and step counter. Maximum absolute error is **1.4953315252697053e-08**, below rtol1e-5/atol2e-7. At least one adapter scalar changed. This is consistency with saved moments, not an independently measured gradient/backpropagation result.

Stopped child `94bc7a48942f` has exactly two committed states0/1 and no pending index. Both match uninterrupted raw tensors and numerical/product metadata, excluding only run ID/lineage. This proves matching stopped prefix, **not successful fresh-server Continue**.

Original-before and original-after receipts agree for both authored fixture bundles. Current original files and workspace source copies independently match these inventories by streaming SHA256/length checks. The development owned base also exactly matches the original development inventory. Source configuration explicitly labels both fixtures locally authored random weights, not pretrained, with no quality claim.

Scope remains partial. The proof runner recorded settlement failure after server exit, before restart; no resume-to3, comparison, standard model run or41-state goal40 evidence is claimed. This audit does not independently establish the reported later process disappearance or watchdog/lock settlement; those require separate custody evidence. Overall acceptance remains incomplete.
