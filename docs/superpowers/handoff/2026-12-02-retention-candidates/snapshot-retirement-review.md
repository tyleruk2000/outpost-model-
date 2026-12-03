# Independent retirement A-r4 review and integration handoff

**A-r4 is approved for the inactive exact-snapshot staging and recovery scope.**
C-r3 retains its earlier inactive CPU proof approval. The increments have
no approval for a worker, route, scheduler, startup consumer or owner data.

A-r4 patch SHA-256
`9c1d490f22240122b4105fb72a786ae492005614a67ad0c826df6de78fc708ca`
matched the manifest. All five after hashes and expected baseline states matched.
Strict forward and reverse application checks passed on a fresh disposable
archive of `0c79941e2340dd945e358dd219b0e44724cdf920`.

The A-r4 correction checks the retained publication's directory on its
actual open descriptor before inspecting the file. The same authority is checked
on both checkpoint and snapshot format directories in the bounded scan. These
checks participate in initial approval and the authority callbacks before move
and unlink. The separately sampled protection generations remain at the end of
both mutation checks.

The independent combined Darwin gate passed 65 checks in 26.30 seconds.
This includes the exact kept-publication ACL probe in both local and named storage,
all four kept-directory ACL variants in the frozen tests, the canonical payload
ACL probes before staging and before movement, higher pending publication, browser
lease expiry at both physical fences, policy change, fresh Host recovery,
unsealed preservation, foreign replacement and storage fault cases.
The evidence file is `a-r4-independent-tests.log` beside this review.
The earlier C-r3 approval, five-check gate and limitations are in
`/private/tmp/modellab-retention-r3-independent-Ur92oC/independent-retention-r3-review.md`.

## Handoff for integration acceptance

- Use one non-reentrant exclusive mutation scope. Hold the real Host operation,
  worker run guard, external-reader lease and transfer lock through exact
  confirmation revalidation and one-file retirement. Bind the scope to Host,
  thread and guard lifetime. Reconciliation may start only after construction's
  existing exclusive lease closes and before normal workers start.
- Keep passive Storage free of reconciliation, writes and tensor proof work.
  Make confirmation single-use and preserve its exact disclosed removal set.
  Revalidate the durable policy, ownership, actual newest publication and
  live protections before each mutation. Claim a current continuation proof
  before authorising any old full save and capture approval generations after
  the temporary proof lease releases.
- Keep unresolved exact staged data protected from rewind, archive, delete,
  retry and reset. Clear a stale prepared intent only after checking its
  canonical original and empty private stage. Leave unsealed staged bytes
  preserved. Check policy-off, stale confirmation and interruption before
  movement, after movement and after unlink.
- Verify per-device native write reservations and local journal writes through
  settlement with concurrent downloads and injected disk/quota failures. Keep
  projected reclaimable space out of admission and schedule proof and
  replenishment after real settled publication without blocking training.
- Demonstrate actual Continue after retiring an older full checkpoint in
  disposable local and named runs. Check the exact remaining file and real
  training continuation, together with the browser and terminal flows. Run
  combined repository gates and obtain independent review of the exact
  integrated freeze before activation. Linux ACL runtime behavior remains
  unverified.

The detailed integration boundaries are recorded in
`/private/tmp/modellab-retention-preview-n_xk4e9z/retirement-integration-boundaries.md`.
The shared repository and owner data were left untouched.

## Reproduction

Run from `/private/tmp/modellab-retirement-a-r4-independent-KnipSH/server`
on the verified extraction.

```sh
runner=/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python
PYTHONPATH="$PWD:$PWD/tests" "$runner" -m pytest -n 0 -q \
  tests/test_retention_retire.py tests/test_retention_staging.py tests/test_docs.py \
  /private/tmp/modellab-retirement-a-review/independent_retire_probe.py \
  /private/tmp/modellab-retirement-a-review/independent_acl_probe.py \
  /private/tmp/modellab-retirement-a-review/independent_publication_probe.py \
  /private/tmp/modellab-retention-r3-independent-Ur92oC/independent_a_payload_probe.py \
  /private/tmp/modellab-retention-r3-independent-Ur92oC/independent_a_kept_folder_probe.py
```
