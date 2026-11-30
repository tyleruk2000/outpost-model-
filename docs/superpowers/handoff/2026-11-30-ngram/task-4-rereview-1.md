# Task 4 re-review, round 1

1. **Read-only placed checkpoints — addressed.** Evaluation disables recovery in the run lookup at `server/modellab/ngram/evaluation.py:204`. The strict opener rereads the placement journal, requires it to be settled and pins the file under the writer's transfer lock at `server/modellab/training/runs.py:722`. It releases the lock before decoding. Ordinary lookups retain recovery by default. The four cases at `server/tests/test_ngram_evaluation.py:329` cover staging, publication, deletion and a journal change after lookup. They verify the journal and file bytes survive evaluation, then check that the ordinary Runs route completes the intended recovery.

2. **Contradictory GPT architecture — addressed.** The strict loader builds the catalogue and checkpoint configurations with the same architecture defaults and compares every field before model construction at `server/modellab/kinds/gpt_kind.py:938`. The regressions at `server/tests/test_ngram_evaluation.py:380` cover the causal mask, head count and residual switch. In a read-only check using the existing Tiny fixture, the original configuration loaded and a contradictory head count produced `input_evidence_mismatch`.

3. **Complete external shard inventory — addressed.** At `server/modellab/datasets/encoded.py:317` the evaluator passes the pinned external folder to the existing inventory validator. The regression at `server/tests/test_ngram_evaluation.py:397` verifies refusal of an unexpected numbered shard and preservation of every external file.

4. **Metadata budget errors — addressed.** At `server/modellab/datasets/encoded.py:290` an oversized record produces a budget error that names the file and limit, with guidance specific to manifests or placement receipts. The tests at `server/tests/test_ngram_evaluation.py:410` cover each record at one byte over its limit and verify its contents are preserved.

**New minor finding.** At `server/modellab/kinds/gpt_kind.py:944`, exact Python type comparison also rejects equivalent numeric spellings for dropout. On the same read-only Tiny fixture, changing only the in-memory catalogue value from `0.0` to `0` produced an architecture mismatch. Both are valid values of the dropout field and produce the same model configuration in use. Normalise that continuous field before comparison while retaining strict checks for integer dimensions and Boolean switches. The ordinary catalogue and checkpoint written together by the lab used matching types.

**Verification.** The implementer's report records all ten new regression cases failing before the changes and passing afterwards. Its final run passed 304 tests across eleven affected suites. I inspected the fix diff against the supplied copies and ran only the Tiny loader check described above. No out-of-scope observations.

**Spec compliance and task quality:** Approved. All four original findings are addressed. The dropout spelling issue is non-blocking.
