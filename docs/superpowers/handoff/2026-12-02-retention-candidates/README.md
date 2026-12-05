# Inactive retention candidates

> The patches named below were applied to the source tree in December 2026 and are in the Git
> history (commits titled "Apply Codex's parked ... for lab-g3c.11.8"). The patch files were removed.

These patches preserve the private work for lab-g3c.11.8. They are review
artifacts, not active application source. The released app only previews
retention and protects open sources. No policy activation or deletion is wired.

Use a separate checkout of base `0c79941` when resuming. The author's combined
candidate applied, in order: snapshot retirement, confirmation, continuation
proof and the older-full extension. Manifests retain the original exact file
hashes. Verify each before applying, then run focused and full gates. Do not
apply an unreviewed patch to a live installation.

| Patch | Review status |
| --- | --- |
| `snapshot-retirement.patch` | A-r4 independently approved as inactive snapshot staging/recovery; 65 checks passed. |
| `confirmation.patch` | B internal confirmation independently reviewed; 20 preview/confirmation checks passed. |
| `continuation-proof.patch` | C-r3 independently approved as inactive CPU proof; five targeted checks passed. The copied review also describes an earlier A-r3 finding, fixed by A-r4. |
| `older-full-unreviewed.patch` | Author's 56 checks passed. Independent review did not finish, so this extension is not accepted. |

The independent review tool stopped during older-full review. Its two last
questions—late resampling of proof inputs, and verification that proof came from
the native continuation check—were not confirmed by completed probes. Preserve
that distinction; do not treat them as either proven failures or settled safety.

Before proceeding, finish that review. Then demonstrate native Continue after
retiring an older full save, with actual model, AdamW and random-state parity;
combine the one-use confirmation under the correct shared mutation guards;
and separately settle fresh-host recovery and platform limitations. The
ordinary owner data, live Outpost and live retention policy remain untouched.
See [the private integration handoff](private-integration-handoff.md).
