# Own Qwen Task2b custody design review

Design-only review of `/private/tmp/qwen-task2b-component3b-custody-design.md`, against approved plan Task2 and real AuxiliaryLease/PendingCustody/ExamplesService contracts. No implementation or native work reviewed. No root files changed.

Initial assessment: composite owner is compatible with prepare's one-owner cap, provided its own child ledger is bounded, sealed and strongly retained. Separate reader UUID preserves exact nonheavy Task1 I/O scope without reacquiring original heavy operation identity.

Six required clarifications sent author, acknowledged as valid:
1. Exact operation schema/location and durable queued record -> actual heavy lease -> registration/claim ordering; empty unsealed composite cannot settle. Shared guard runs before heavy lease yields, so no exclude-current bypass.
2. Undefined construction-aborted receipt must be specified or removed; ordinary preconstructor failure needs explicit bounded terminal, lost/unbound allocations remain unknown.
3. Child supervisor/terminal/descriptor-close ordering must distinguish resource handles from terminal-writing ledger handles; failed final closure retains volatile ownership.
4. Preparation publication before terminal has a crash window; no available receipt/response until joined durable terminal/commit authority is validated.
5. Tokeniser-only children must have exact tokeniser allowfiles, no weights or sibling heldout references in train sandbox.
6. Max two serial exact roles, no active overlap, irreversible admission seal, and operation-wide budget.

Root ruling: 600s whole preparation attempt covers both children, validation and pauses, never reset per role. Max two serial roles train/heldout. Conservative refusal of unrecognised aborted shape accepted, but routine preconstructor failure requires explicit retained-owner terminal.

Additional integration requirements: ticket before admission/thread dispatch; existing host thread registry retains job/composite through cleanup; reset/shutdown sees unresolved pending/read/heavy ownership. Shared guard hook/schema change is separately reviewed root patch. No generic fixed unsettled predicate alone can establish composite completion, because absent process/lock/watchdog is not proof of completed construction or sealed child ledger.

Status: awaiting revised design; initial draft not yet accepted.

## Final revised design decision

**Accepted for private implementation**, scoped to the revised design including its explicitly superseding amendments and final wording corrections. Reviewed design SHA256: `8b61616e1771ae8840b00672881c09ed97e8ce4c332d23a1c941b78354e26b8d`.

The final revision resolves all six initial gaps and three follow-ups: irreversible seal is before final composite settlement, child1 closes all resources before child2; completed terminal binds exact preparation_revision; separate live operation authority covers current permission/cancellation at final terminal publication after reader closure and fresh GET/Start access remains mandatory. Registration-failure is explicit and cannot masquerade as zero-owner proof. Intent-only allocation/binding uncertainty remains blocking.

Root ruling of whole-attempt600s and two strictly serial roles is incorporated. No additional owner-scope ruling is required. Shared queued-state issuer/guard schema and host thread admission hooks remain separately reviewed root integration dependencies: no public execution may be enabled before those are concrete and tested. Actual implementation, descriptor/constructor fault tests, real harmless-child custody, source closure and native preparation are **not** approved or measured by this design review. Frozen fixed Qwen contracts remain unchanged.
