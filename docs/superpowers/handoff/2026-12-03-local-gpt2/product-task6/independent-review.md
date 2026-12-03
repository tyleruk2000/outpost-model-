# Independent Task6 fix2 review

Verdict: changes requested for one remaining journal-authority race. Reviewer is independent of fix2 author. Root and frozen candidate source were not edited; no native/model work occurred.

Frozen full patch SHA256 5f10a71c0995641391a80199ab0479328b58e7bd608ee2e93607afbda3a5bbbe and both exact delivery files verified. All four dependency draft hashes match hashes.json, including concrete Gpt2RunLease ownership f144727b94eadae2b307a4f2394a259370ddb9c6d5800a7a9c44e530d70caf8e.

The requested payload-prefix correction is sound: ordinary publication now validates prior committed states in its mutation scope, retaining directory/payload pins through the final index callback. The residual original payload deletion probe passes. recorded_steps parses bounded strict config/index metadata only; its private test proves no checkpoint payload or step journal is read, and pending publication remains separate from recorded steps. It grants no saved-byte availability or privacy permission.

Independent combined command ran publication/checkpoint/run-ownership tests and all original reviewer probes: 76 passed. Added journal-prefix probe produced 1 failure, retained in /private/tmp/gpt2-task6-fix2-review.log.

## P2: validated journals are not retained through final index commit

_checked_step discards the CompletedFile pins returned for `.operation.json` and `.complete.json`, retaining only the checkpoint payload pin. The validated prefix can therefore cease to have valid publication evidence during the append. /private/tmp/test_gpt2_publication_journal_review.py changes step0/.complete.json to `{}` at step1 final index temporary fsync. Publication succeeds instead of refusing; the new index includes step1 even though committed_steps can no longer validate its earlier prefix. The existing payload-mutation fix does not detect this because payload bytes and step-directory identity are unchanged.

Retain and recheck both validated journal identities in the mutation scope for ordinary publication and recovery. Apply the same rule to newly written destination journals. New journal pins must originate from the trusted write or a canonical-content verification against the expected journal; capturing arbitrary post-write bytes as the baseline would leave a write-return mutation gap. Existing config/index pins already cover their corresponding final callback identities.

Suggested narrow regression matrix: prior/new begin and complete journal mutation during final index fsync, recovery prefix mutation, and changed new complete journal at exclusive-write return. Prior authoritative committed list must remain unchanged on refusal.

Root is preparing fix3 privately; no copy to main or acceptance is claimed. Existing parent lifecycle, permissions/reset/archive/deletion, combined source lock, native restore/stop/restart/comparison and real API/browser proof boundaries remain outstanding.

## Fix3 final review — accepted

Frozen fix3 full patch f02329ae12714d08f851da7e8d6eb24fc8e74e719d12b287361842384fbc288a and publisher source 65380f0425952819d6c0b3fd3f194ba64eba74e40321da89a49e008588701698 match the exact package and current private tree; all dependency draft hashes still match fix2's recorded dependencies.

Both validated existing journal pins are now retained in the active scope, including recovery. New journal writes are immediately read canonically and compared with the expected object before retaining their pins; post-write corruption cannot become the baseline. Scope callbacks therefore cover config/index, prior/new payloads and prior/new begin/completion journals through final index commit.

Independent publication/checkpoint/run-ownership suites plus all three original reviewer probe files: 87 passed. Includes normal/recovery prior/new journal mutation and immediate post-write mutation. The original independently failing journal probe now passes. No remaining actionable component findings; Task6 publication component accepted. Parent integration, combined execution source lock and actual native/API/browser acceptance remain separate boundaries.
