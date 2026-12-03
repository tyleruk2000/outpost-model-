# Independent review of private retirement and continuation r3

C-r3 is approved for its inert native CPU proof scope. A-r3 requires a
kept-publication directory permission check. Neither verdict covers worker or
HTTP integration, activation, or retirement of full checkpoints.

## Exact artefacts

Both patches applied to a fresh `git archive` of
`0c79941e2340dd945e358dd219b0e44724cdf920`. Strict forward and reverse application
checks passed. Both patch hashes and all nine before/after file manifest entries
matched.

- A-r3 `b4373ba27c31043e91e3a14b2bbdfa5b927fbb1a8a4314fa41c58bdc978f642b`
- C-r3 `27deb7843daef1b7240299fe21d5251d1af6dd79e6325c75feed71984faa456f`

## A-r3

Ten targeted checks passed in 8.67 seconds. Native fixtures reproduced the
pending higher publication and expiry probes against the corrected code.
Delaying verification past browser lease expiry before a move preserved the
exact canonical snapshot. Delay before unlink preserved the sealed staged
inode and its pending intent. The preflight and late checks rejected an actual
writable ACL on the canonical source directory for local and named placements.

**P1. The retained publication's directory remains outside the checked
ownership boundary.** `server/modellab/training/retention_retire.py:259`
checks the kept file, while the checked namespace for its name is its parent
directory. The bounded scan also reads that directory without checking
authority at line 234. A Darwin ACL granting write permissions only to the
kept checkpoint directory allowed both local and named disposable retirements
to proceed. The transaction therefore accepts a retained publication whose
canonical binding can be changed by another principal where that directory
is accessible. The transaction protocol says the held directories must have
no extended ACL. Require the checked owner, mode and ACL on held publication
format directories before trusting the retained version and the current scan,
and preserve the check at both mutation fences.

The new independent probe reproduced two failures in 4.85 seconds. It exercised
permissions and a normal internal retirement on disposable fixtures.

## C-r3

Five independent targeted checks passed in 15.30 seconds. The actual native
Continue endpoint and the proof both refuse invalid ZIP alignment metadata.
The isolated proof refuses the switched accelerator selection both at creation
and at claim. A real CPU GPT with dropout resumed from an intact save set and
matched uninterrupted weights, AdamW slots and RNG. The raw envelope guard
checks native record interpretation before feeding the normalised tensor
decoder. The parent uses the ordinary worker's CPU device resolver at creation
and recheck.

The earlier 53-check compatibility run covered C-r2. This r3 review ran the
targeted gate serially while the parent release gate was in progress.
Actual Continue after older full-file retirement, single exclusive mutation
scope and complete integration gates remain pending. Linux ACL and real
accelerator behaviour were unverified. No shared or owner data changed.

## Reproduction

Run these serially from
`/private/tmp/modellab-retention-r3-independent-Ur92oC/server` on the
SHA-256 verified extraction.

```sh
runner=/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python
export PYTHONPATH="$PWD:$PWD/tests"
"$runner" -m pytest -n 0 -q \
  /private/tmp/modellab-retirement-a-review/independent_publication_probe.py \
  ../independent_a_payload_probe.py \
  tests/test_retention_retire.py::test_expiration_during_publication_verification_refuses_before_mutation \
  tests/test_retention_retire.py::test_retirement_refuses_public_write_acl_on_payload_folder
"$runner" -m pytest -n 0 -q ../independent_c_probe.py \
  tests/test_retention_continue.py::test_proof_refuses_when_native_auto_now_resolves_to_accelerator \
  tests/test_retention_continue.py::test_bounded_child_proves_the_native_next_update_and_actual_continue_repeats
"$runner" -m pytest -n 0 -q ../independent_a_kept_folder_probe.py
```
