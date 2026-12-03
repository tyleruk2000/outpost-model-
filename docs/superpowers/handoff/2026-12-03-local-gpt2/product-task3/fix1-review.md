# Task 3 fix1 scoped independent rereview

Verdict: the sole P2 from the original independent review is resolved. Task 3 component accepted within its documented scope; Task 2/4/6 integration remains outstanding.

Independently verified full patch SHA256 `4650b0b5941384650528b59d3ee39bc03c338d340487f6e85f49625f2736549c`, incremental patch SHA256 `81b53085ccf20a86dc3f899138204b0916f6a34345da912be8d661c92cf9982b`, and all four resulting source/test hashes against the candidate tree.

The incremental change introduces a shared limit-plus-one helper and uses it at all three formerly unbounded parent JSON reads. Excess bytes are rejected before JSON decoding. Existing size checks, descriptor checks, privacy-before-prepared-text ordering, current asset authority, and publication semantics are preserved. Three deterministic tests grow genuine disposable files after the descriptor's initial check, verify only limit-plus-one bytes are requested/read, and prevent oversized decoding. These directly cover the original defect.

Independent bounded rerun: parent preparation plus contracts, **90 passed in 3.40 s**. Optional implementation and tests retain their original reviewed hashes (11 tests previously independently passed), so an optional rerun was unnecessary. No additional blocking finding in this scoped diff.

No candidate/root edits, owner data, native/model jobs, downloads or external calls. Checked-file transport for large preparation evidence and full lifecycle/recovery acceptance remain later integration obligations exactly as in the original review.
