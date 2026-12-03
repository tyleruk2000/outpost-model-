# Own Qwen Task2b component3b2 independent review

Verdict: changes required for two P2 findings. Reviewed only actual filesystem/scheduler/no-launch custody; no process/native/tokeniser/model work or successful-exit simulation was performed.

Verified frozen patch `5ea94cbdd45578bca00188fdbc9f4c0e1a8b342a7decf0a649ea2f54095d1eeb` and four reconstructed content hashes against component3b2-hashes.json. The private working tree/report were inspected against the accepted3b design and prior component interfaces.

## P2: active admission can return after the absolute deadline

CompositeOwner.check_active checks its clock before binding.recheck, which invokes external reader-authority callbacks and performs input validation. It does not check the clock afterward. A real binding whose callback crosses started+600s still returns active successfully. The same invariant must hold for callbacks used during durable launch/claim or eventual completed-terminal publication; a check at operation start is not sufficient.

A real-worker/reader/pending/heavy-lease test advances the injected monotonic observation only from the existing reader callback. check_active returns instead of raising TimeoutError. Require a final clock check after callback/I/O work and ensure completed-publication authority checks carry the same immutable whole-attempt deadline. Failed/stopped cleanup must remain possible after expiry.

## P2: durable original bytes and strict types are lost at comparisons

LedgerFiles.read accepts noncanonical re-encoding, although the design defines canonical UTF8 durable records and downstream hash links use digest(decoded_value). Adding a newline changes original record bytes but leaves the decoded hash-chain meaning unchanged. In addition, LedgerFiles.__init__ compares decoded operation.json to the strict expected operation using Python dict equality: replacing integer version1 with boolean true is accepted. The saved operation then has different canonical bytes/digest and violates the strict operation schema while the custodian considers it matched. The post-write `self.read(name)==value` comparison has the same alias weakness.

Enforce canonical original record bytes and exact canonical/raw equality to the expected operation/write payload; validate the actual decoded operation rather than relying on equality against a validated argument. Do not change the approved digest rule or silently normalise stored records on restart. Future supervisor/claim receipt digests must bind precisely the checked bytes or require the same canonical representation.

Independent probes `/private/tmp/test_qwen_c3b2_review.py`: deadline crossing, noncanonical record encoding and operation bool/int substitution, **3 failed in1.66s**, log `/private/tmp/qwen-c3b2-independent-probes.log`. The first exploratory deadline run had an extra fixture teardown error because the assertion interrupted the fixture before lease confirmation; the retained probe now explicitly confirms only after the real owner successfully finishes stopped, and produces three clean intended failures.

## Verified behaviour and limits

Actual owner registration precedes CompositeOwner construction; strong references preserve composite/child/file/native histories, including constructor failures. Child intent and directory binding precede launch eligibility, and durable prelaunch completion does not imply a returned or exited process. A retained native instance remains unsettled in this slice. Default preinitialization settlement is false. Known no-launch terminals require actual handle closure; sticky close failures prevent retries against recycled descriptor numbers. FinalAuthority duplicates checked permission metadata and retains independent ancestry across row-reader closure, with callback-before-final-pin ordering. Failed/stopped custody metadata is permitted after revocation without publishing prepared private content.

Ledger I/O uses bounded nofollow readonly single-link pins, exclusive fsynced publication and checked ancestry; the restart reader bounds top/child entries and holds supervisor descriptors through its final callback/inventory checks. Synthetic complete-ledger fixtures are parser coverage only. Real inherited locks/process/watchdogs, runtime/source authority and complete preparation remain unimplemented and are not inferred from these records.

Fresh independent new-component tests: **18 passed in1.81s**. Full reported focused join, including prior11 independent probes: **122 passed in1.94s**, serial server interpreter/private PYTHONPATH, `--noconftest -o addopts=''`. No root source edits, subprocesses, network, numerical work, source approval or full gates. Author/root received all findings; no additional confirmed actionable finding in this review.

## Corrected component3b2 — independently accepted

Verified full corrected patch `5c68f93775bcd5edaf4f2b232dd4d4c0b58474881b8d1042e0e019bde5d429b0`, incremental `f8bb3f8756cff12a9884fc6c36cb8ae096e2f14d35575a6c3f0d52b8bca69406` and all five final file hashes. Active checks and pre-registration now recheck the same immutable deadline after external binding work; completed-publication checks bracket final authority with that clock. Failed/stopped cleanup remains available after expiry.

Ledger decode now rejects noncanonical original bytes. The actual on-disk operation is strictly validated and canonical-byte compared to the expected operation, and postwrite comparison uses captured original bytes rather than Python dictionary equality or the later mutable input value. This resolves both re-encoding and numeric-boolean alias probes.

Fresh independent joined run: **129 passed in2.24s**, including all original three3b2 probes, prior independent probes and the actual final-authority publication-clock regression. No remaining actionable finding. Accepted only at this exact filesystem/scheduler/no-launch custody component identity. Real native-exit integration, guarded supervisor, runtime/source approval, complete preparation and readiness remain explicitly unproved. No root/native/subprocess work performed.
