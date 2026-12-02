# Independent exact-source protection review

Reviewed the 43-file patch `6d66b767981998ceac2172f8dc5e1eae996ca279439fea4a8b8b2c2314068148`
over `3e11678`. The reviewed candidate and shared workspace stayed read-only.
Four original probes in `independent_exact_probe.py` and
`independent_adapter_probe.py` passed in 6.24 seconds on disposable
managed roots.

- A held hosted adapter decode protected the exact native snapshot. Manual
  removal returned `checkpoint_in_use` and the snapshot stayed present.
- A disconnected ASGI stream had already entered the real generation
  iterator. The same manual action was refused while its worker waited and
  succeeded after the worker returned. The probe supplies local loopback
  origin and host headers, as the normal app requires.
- Two tab leases held one snapshot. Releasing the first left automatic
  retirement deferred. Releasing the second allowed that same snapshot to
  retire through the existing path.
- A snapshot and full checkpoint coexisted at step 12. A pinned snapshot
  model-state request succeeded. Omitting its format from the tensor catalogue
  request returned `checkpoint_changed`. Forwarding `format: snapshot`
  returned the verified snapshot catalogue.

## Findings

1. **Exact catalogue caller correction required before integration.**
   `VerifiedArchitecture` and `VerifiedTensorPanel` reconstruct the source
   from run, step, revision and consent. Both omit the new optional format.
   Forward it and include it in request dependencies. The mismatch above
   gives a concrete same-step reproduction. The implementing agent owns
   this correction and will provide a successor patch. Preserve this while
   merging the simultaneous architecture edits.
2. **The backend implements bounded browser capability transport.**
   The frontend contains no callers for protection receipt, acquire, renew or
   release. Visible and engaged renewal and explicit tab controls are the
   remaining client work, as the candidate report records. A successful API
   probe alone is no evidence of automatic browser engagement.
3. **Before adding policy preview/apply, finish the planned per-run
   generation binding.** `retention_sources.protected` and
   `retention_browser.protected` filter identities by run but return a
   catalogue-wide generation. This can conservatively invalidate a preview
   on unrelated work. It cannot unlock another source in the reviewed native
   guards, which use the exact protected set. The future reviewed policy must
   either bind the requested run’s own generation or explicitly document
   any catalogue-wide invalidation it chooses.

The native guards and API portion can proceed after the exact-format caller
fix and combined gates. Browser UI, policy preview/apply, measured owner
enrolment and authorisation, and durable per-file retirement remain pending.

## Corrected freeze

Verified the successor patch
`8187d050ec81c76b4822ba4707ffe7fee64633e5bddd2b5dfaa7141add344f69` in
`/private/tmp/modellab-retention-sources-fix1.MJk38m`. All 48 candidate hashes
match. The original backend bytes are identical. Only eight web paths
changed. Strict forward and reverse checks against the pristine base and
result passed.

Architecture and Saved tensors both forward the selected format and the
transport rejects an unexpected echoed format. Prompt transport checks
the echoed format too. Playback checks that the selected format is still
listed. That preserves a snapshot when a full save with the same step
appears. Four focused format and snapshot tests passed independently in
3.45 seconds. The native and wire increment is approved for the combined
gate. Its browser controls and policy work remain pending.
