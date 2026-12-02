# Managed external reader correction after independent review

2 December 2026 · lab-g3c.11.6 · Isolated original-CLI source

The first correction passed 209 tests, then independent review found three remaining failures. A busy catalogue could temporarily occupy the original pathname while a path-based list or token lookup ran, then be moved out before the final identity check. The trainer also returned a model when its pinned checkpoint changed during native decode. The earlier candidate is preserved separately.

## Bound source reads

- Managed scope now provides descriptors from the same catalogue root held by the admission lease. Run IDs, config, status, metrics, local step directories and the archive or named-placement receipt are selected from that root. The managed catalogue still lists pending named operations without completing them. Storage settings for named and archive sources come from the pinned catalogue. The final save opens the held local file or the independently checked archive or named file.
- Prepared data selection opens dataset and tokeniser records from the same authority. It anchors the manifest, matching-text recheck and actual prepared shard descriptors. A token reader carries the physical catalogue identity from that admitted selection. The independent map lease must match the recorded identity. Named placement still checks the stored location and version receipts. An escaped managed NumPy slice has immutable bytes as backing, so a forked client can read the detached values after the parent's mapped source closes.
- Managed Trainer restore passes the exact selected version to the native reader. It verifies the pinned descriptor and current selected entry again before returning. Failure closes its prepared token source even when the exception remains referenced. The ordinary Trainer still follows its existing restore path.

```
external call -> shared admission on the catalogue inode
  -> held run or dataset directory -> checked selected file
  -> stable version and catalogue identity -> detached result or leased token source
```

The new tests move a second independently enrolled and busy root into the original spelling during list selection and prepared token selection. At an entry boundary, a changed root is refused. A replacement during opened-directory enumeration or shard lookup cannot replace the held source. A native Torch decode barrier changes an actual checkpoint's version during load and the Trainer refuses. The original list and decode regressions failed before this round of fixes. The reviewer independently reproduced the token failure on the first candidate.

## Verification

The final 12-target gate passed 258 tests in 31.55 seconds on Darwin. It includes the exact external-reader changes, ordinary Lab usage, full and snapshot saves, named storage, archive transitions, token encoders, dataset and tokeniser regressions and teaching docstrings. The separate original archive gate was 149 passed, and the first correction's seven added checks demonstrated seven failures against the original source. Linux was not exercised.

The exact rereview patch is `external-reader-rereview.patch`, with SHA-256 `f051400f081114af932dd787bdbee600a26e4e2660c5177fb5faa219a75dbced`. All 14 changed-source hashes are in the adjacent manifest. Forward apply to the original CLI baseline and reverse apply to the rereview copy passed. This evidence is separate from the publication foundation. Current-source integration, managed host ownership and any guarded retirement still need their own review and gates. No live catalogue was enrolled or used.

The original dependencies and parked assumptions are identified in the [archived CLI handoff](../2026-11-30-embedding-lab/retention-parked/HANDOFF.md). See the [independent review](external-reader-independent-review.md) for verification of the corrected source and three adversarial rereview probes. Additional disposable checks exercised managed archive and named checkpoint catalogues, connection checks and real model loads. The named Trainer also restored its checkpoint.
