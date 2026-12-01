# Independent numerical review of lab-g3c.9

Reviewed the original two-file patch with SHA-256 9f35f4baaad7511b0113bbbe13f5d4d5529eafe2a645238b4c73866211d8ea67. Both source file digests and the numerical receipt digest match the author’s report.

**Specification verdict — changes requested.** One endpoint tie can displace the lower token ID from the reported neighbours. The fixed-reference PCA, shared frame ranges, variation measurements and zero-norm treatment otherwise follow the approved core contract.

**Code quality verdict — changes requested.** The same finding requires a small change in the order of operations and a regression test. The table and frame bounds precede the numerical allocations, the float32 inputs promote to float64, and all published numerical structures are immutable. No other blocking issue found.

## P2. Order and truncate the bounded cosine scores

In server/modellab/inspect/model_projections_math.py, lines 276–277, the code sorts and truncates raw similarities before applying the allowed round-off correction. For a little-endian float32 table with rows [[-60,24],[-180,72],[-300,120]], query ID 0 produces 1.0 for ID 1 and 1.0000000000000002 for ID 2 on this machine. Both are exactly 1.0 in the returned evidence. The full result places ID 2 before ID 1, and limit=1 returns only ID 2. With valid full-precision scores tied, the contract gives ID 1 priority. After rejecting excessive overshoots, bound all similarities to [-1,1], sort by those values and ID, then take the limit. Cover both the ordering and the cutoff. Preserve the existing test for unequal scores that only look equal after display rounding.

## Independent evidence

- Inspected the reference-only scatter fit, descending numerical rank test, sign convention, full tied-block projector including its tail beyond axis three, two-pass orthogonalisation, and unit-axis check. The analytic tests include a tilted four-way tied subspace, near ties, one-row and low-rank tables, translated/compressed frames and null versus zero retained variation. The same reference axes yield all three coordinates on every frame and each dimensionality takes a cohort-wide maximum radius.
- Reopened the existing disposable CPU saves 0, 2 and 3 directly, checked all three file digests, saved steps and frozen tokeniser digests, and recalculated the receipt from native rows using independent SVD. Largest absolute discrepancies were 6.12e-14 for basis entries, 1.44e-14 for coordinates and 6.11e-16 for spread fractions. The common radii agreed within 2.50e-15. All three complete ID 7 rows and neighbour orderings agreed, with maximum cosine discrepancy 8.33e-17.
- The raw profile measures one local authored fixture and two synthetic near-limit shapes with explicit BLAS environment settings. It includes process peak memory, and the author correctly limits the timing claims to the numerical core. The caller must still perform pre-copy admission from source metadata, bind the ordered table bytes to verified source and frozen vocabulary identities, and enforce publication, serialisation and concurrency bounds. End-to-end resource measurements and the reader, consent, jobs and UI remain integration work.

## Correction 1 independent verdict

**Specification approved. Code quality approved for the two-file numerical core. P2 addressed.** The fix validates every cosine before applying the permitted endpoint correction. Its sort and limit then use the same full-precision scores returned to the caller. Distinct scores inside the valid interval preserve their numerical order.

Verified the fix-only patch SHA-256 065815254c4602a193e6e1fc520ce0d06cc797dd1f4aa854a71c76a48ad667c1 and its reverse applicability. The implementation SHA-256 is 42362ea746ba687dc5b8b2b7e4a4568b0064bcb346f3632ffe033bf1f10f0e6a and the test SHA-256 is 3ad3056e03599c5bce537e2ec8fbb9578ca86f057ce3fa9e561169a2b148cdc2. Independently exercised positive and negative endpoint examples at limits one and two. Both gave IDs [1, 2] and retained ID 1 at the cutoff. The author’s regression covers the reported proportional rows and cutoff and preserves the existing rounded-but-distinct case. The author recorded 25 passing focused tests. No new finding in the correction.
