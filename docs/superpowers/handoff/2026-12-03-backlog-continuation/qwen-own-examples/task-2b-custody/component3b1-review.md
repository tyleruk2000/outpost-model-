# Own Qwen Task2b component3b1 independent review

Verdict: changes required for one P2 current-permission finding. No other confirmed actionable finding in the scoped ledger/OperationBinding component.

Verified frozen patch `9c1d140cd392b52803d339cde39c1d48723832b6dbe58b616298ac14819272ee` and all three reconstructed file hashes against the supplied manifest. Review used private `/private/tmp/qwen-own-task2b`, the root request-digest ruling and approved3b custody design.

## P2: final reader callback runs after current permission validation

OperationBinding.recheck ends with `self.examples.recheck(); scope(); lease.assert_active()`. The last scope call invokes the supplied reader stop/current-authority callback after the final owned-reader permission pin has been checked. If permission changes during this callback, the binding returns successfully with revoked authority. The heavy lease assertion does not recheck the reader's permission record.

Independent `/private/tmp/test_qwen_c3b1_review.py` uses actual TrainingWorker, imported private examples, active owned reader, PendingCustody and heavy prepare lease. It revokes through ExamplesService.revoke during that final callback and expects refusal; the test is RED because recheck returns successfully. Five additional strict-terminal numeric-truth probes pass. Log `/private/tmp/qwen-c3b1-independent-probes.log`: **1 failed, 5 passed in2.55s**.

Run the external scope callback before the final OwnedExamples recheck, followed by the callback-free heavy lease assertion. Keep current authority checks after every external callback that can take time or trigger changes. This is a live-authority prerequisite fix, not a request for a new scheduler or public API.

## Verified contracts and evidence

Strict request schema excludes only actual scheduler generation and derived request_revision; canonical request digest binds every supplied field. Full operation revision then binds the generated ticket identity. Concrete binding requires exact scheduler/reader classes, matching worker/root, distinct actual heavy and nonheavy operation IDs, real ticket request digest/job/kind/generation and current registered lease. Text-free role input/receipt hashes derive from the held reader and accepted partition validator.

Ledger validation requires exact field inventories and8KiB records; all teardown booleans use literal true, unsupported values and aliases refuse. Two roles have fixed order, no unexplained children or records, matching inode/device/name and hash-linked claim/intent/binding/launch/terminal coverage. An intent without binding is unresolved; never-launched records cannot coexist with launch/supervisor evidence; failed first child cannot precede another child. Completed result requires both successful exit-shaped records and exact preparation revision; registration-before-claim failure has its distinct strict record and cannot coexist with child coverage. Metadata does not prove actual locks/processes/watchdogs or volatile closure, and the module/report explicitly retain that boundary.

Fresh independent new-component suite: **11 passed in0.96s**. Joined prior eight pure/filesystem files, new two server files and prior five independent3a probes: **97 passed in1.24s**, server interpreter with private optional/server test PYTHONPATH and `--noconftest -o addopts=''`.

No root edits, subprocess/native/tokeniser/model jobs, network, source approval or full gates. Durable writer, volatile composite custody, real child/reaping/lock evidence, queued issuer/restart scan integration and readiness remain future components. Author has the sole finding; correction awaits same-reviewer verification.

## Final permission-callback correction — component accepted

Verified exact corrected full patch `cbc87109a7afa430922a2530b528c7eff5c68bd2b481e6fce319e206a73fe145`, incremental `5947eb9d213d0ba94792e1a48af0848b6ec6818457e71e072d7276d002ac57d0` and all three actual file hashes. The final explicit scope callback is now followed by the real OwnedExamples permission-pin verification and then only the callback-free active-lease assertion. Rejection semantics and existing identity checks remain intact.

Fresh independent joined run: **104 passed in1.30s**, including the original real-scheduler revocation probe, all earlier independent3a probes and strict terminal numeric-truth checks. No remaining actionable finding. Component3b1 accepted at strict metadata/concrete-binding scope at this corrected identity. It still supplies no durable writer, volatile composite/process settlement, actual guarded launch, runtime/source approval or readiness. No root/native work performed.
