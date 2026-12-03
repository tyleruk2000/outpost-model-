# Private retention integration handoff

The baseline is an archive of released main at
`0c79941e2340dd945e358dd219b0e44724cdf920`. The `accepted` copy
strictly applies the previously reviewed A-r4 snapshot transaction, B
confirmation and C-r3 CPU proof. Source hashes and forward and reverse
application were checked against their frozen manifests.

| Exact patch | SHA-256 | Review status |
| --- | --- | --- |
| A-r4 snapshot transaction | `9c1d490f22240122b4105fb72a786ae492005614a67ad0c826df6de78fc708ca` | Independent approval within inert snapshot scope |
| B internal confirmation | `729f4f906f7fa1a10c8ffd204150d3a01c345c63591de7d24045124cac16d4c8` | Parent review within inert proposal and claim scope |
| C-r3 ordinary CPU proof | `27deb7843daef1b7240299fe21d5251d1af6dd79e6325c75feed71984faa456f` | Independent approval within inert continuation-proof scope |
| Separate older-full transaction extension | `6f39eecd75bfe5b42dab7aaa64fd8c5d2c0cecf7539636da7428768d5fa244ea` | Independent review interrupted |

The last patch touches `retention_retire.py` and `test_retention_full.py`
and is frozen alongside its two-file manifest. The author green gate was
56 passed in 20.29 seconds. Both added regressions used disposable native
ordinary GPT runs with dropout on CPU. In both local and named placement
they exercised the real worker storage guard, one exclusive owner
admission, the shared transfer lock and a held catalogue descriptor.
They checked refusal without the exact newer full's proof, interruption
after the canonical move with the original exact inode still staged,
preservation with missing or expired proof, successful same-Host recovery,
and the unchanged exact newer full and snapshot. On the accepted
predecessor, both regressions failed at approval construction because an
older-full approval was unsupported. Logs are
`full-extension/full-stage-red.log` and
`full-extension/full-stage-green.log`.

Two independent-review questions remain open. The full proof recheck
precedes potentially slow publication and source checks in the final
authority callback. The existing final time/protection check does not
itself resample the proof's exact current inputs. An independent barrier
during those checks would establish whether an intervening relevant
change can cross the move or unlink boundary. The proof is also a public
frozen dataclass whose constructor accepts a recheck callback. The new
retirement authorisation boundary needs a review of how the genuine C
result is authenticated, given the proposed internal claim call surface.
No independent failure probe was completed for either question.

No claim-to-retirement integration or post-retirement Continue acceptance
was performed. The original C-r3 parity test resumes with the original
saved set intact. It establishes a useful native baseline while leaving
the specific post-retirement claim open. After the extension review
settles the proof boundaries, the next exact test is to claim one
disclosed older full for removal while retaining the newest full and
protected snapshot. It must use the actual worker guard followed by one
exclusive admission and the transfer lock through settlement. Exercise a
competing reader and run ordinary Continue from the retained full in
local and named layouts. Compare the finished model tensors, AdamW slots,
batch RNG and CPU dropout RNG against uninterrupted native training.
Verify canonical bytes, ownership receipts and interrupted recovery.

A supported fresh-Host full-stage recovery with current authority is
still required before live integration. Policy activation, worker
scheduling, startup recovery and owner mutations are outside this
private evidence. Shared source, live data and owner policy were untouched.
