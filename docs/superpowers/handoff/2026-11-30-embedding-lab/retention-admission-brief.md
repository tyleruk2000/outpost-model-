# Checkpoint retention: process admission foundation

Part of lab-g3c.11.2. Read retention-admission-design-review.md first: its
recommended split-role protocol and foundation gates define this increment.
The root controller chooses that reviewed alternative: independent permanent
host-owner and external-reader files, without upgrading a shared lock.

## Deliverable and limits

Implement a small anchored, closeable admission primitive under storage and
deterministic tests on disposable roots. This increment is not attached to the
app, training, reset, Lab or checkpoint readers. It cannot retire checkpoints,
enable a policy, recover storage or change the owner's data. Only its own
explicitly created coordination metadata may be written in a practice root.
Keep the public interface small enough for later integration at the reviewed
startup and reader boundaries. A successful exclusive probe grants only an
admission context; it does not itself authorise any file operation.

Use the reviewed three roles: writable owner, independent external reader and
owner-only nonblocking exclusive probe. Pin the catalogue identity and metadata
directory, securely create/reopen stable regular single-link lock files, and
reject changed anchors, symlinks and unsupported cases. Never unlink lock files
to unlock. These files sit outside the collections removed by ordinary reset.
Make explicit close idempotent; nested independent readers cannot release each
other. Reject a second writable owner even in the same process. Avoid ambiguous
process-global cache lifetimes. Close-on-exec and child handling must preserve
the parent's lease across fork; a child cannot use an inherited owner handle.
An explicit absent capability remains distinct from contention. Document local
single-host/cooperating-client scope, and never claim an NFS/SMB safety proof.

## Verification

Exercise independent OS processes, not only threads: competing writers, two
readers, owner exclusive probe while readers hold, reader admission during an
exclusive probe, failed tries leaving existing protection intact, normal and
abrupt exit, nested scopes, aliases and inherited descriptors. Include hostile
lock-file/root replacement and partial first enrolment. Tests must have bounded
waits and guaranteed process cleanup. Check close after failure and no leaked
descriptor, no checkpoint write/deletion and no production entry-point change.
Run the actual Darwin platform tests here; Linux-only assertions must be labelled
as such rather than reported executed. Unsupported platforms fail conservatively.

## Ownership and handoff

Own new server/modellab/retention_admission.py and new
server/tests/test_retention_admission.py only, plus private test helpers if
necessary after reporting their proposed paths. No existing shared file edits,
commits, Beads changes or subagents. Root owns integration and bookkeeping.
Report the API, protocol/lifetime reasoning, test commands and actual results,
limitations, exact source hashes, frozen source copy and review patch under
/private/tmp/modellab-retention-admission-*. Independent review must approve
this foundation before the runtime is attached; the separate ownership,
publication, source lease and recovery gates still apply afterwards.
