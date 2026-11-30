# Independent re-review of fix round 1

## Finding verdicts

1. **Ambiguous search rows — addressed.** The parser preserves the complete row when its delimiter occurs more than once. The screen renders that text literally and uses the validated passage number for Read. The regression cases cover punctuation in both the title and the excerpt. See `server/modellab/datasets/outpost_mcp.py:170`, `web/src/features/datasets/OutpostMcpSource.tsx:134` and `server/tests/test_outpost_mcp_datasets.py:431`.
2. **A failed parent-directory sync leaves a published private receipt — addressed for the reported failure.** The writer holds the original directory open across rename and invokes rollback on a sync error. The new route tests cover an ordinary failure, the published directory being moved, and a replacement during rollback. They check HTTP 507, preservation of replacement directory contents and a successful second Read with a one-receipt quota. See `server/modellab/datasets/outpost_mcp_receipts.py:160` and `server/tests/test_outpost_mcp_datasets.py:442`. The new rollback introduces the separate child-file issue below.
3. **Canonical destination before Connect — addressed.** The form validates the address before showing it, compresses IPv6, removes default ports and submits the displayed destination. Unsupported inputs disable Connect. The web regression covers both original examples and verifies that editing sends zero MCP requests. See `web/src/features/datasets/OutpostMcpSource.tsx:12`, line 81 and `web/src/features/datasets/Sources.test.tsx:90`.

## New breakage in the fix

**Important — rollback can delete a replacement file.** In `server/modellab/datasets/outpost_mcp_receipts.py:117`, checking a child’s identity and unlinking its name are separate operations. Holding the parent directory open preserves its identity while its contents can change. A child replaced after the check can therefore lose unrelated contents, while a moved original can retain the private text. The writer closes its file descriptors before publication at line 165. Retain access to the originally written files until publication succeeds so failure can clear their private bytes directly. Claim and verify entries before destructive cleanup, using the repository’s private staging pattern. Add a focused regression for replacement of an individual child during rollback. The round’s regression tests cover replacement of the containing directory.

**Minor — opening the staging directory can leave an empty staging entry.** At `server/modellab/datasets/outpost_mcp_receipts.py:159`, directory creation succeeds before the guarded block begins. An open failure on line 160 leaves an empty staging directory until startup cleanup. Include that acquisition failure in the cleanup path while preserving any replacement.

## Verdict

**One important fix remains.** I compared the three runtime paths and their changed tests with the supplied pre-fix snapshot. The implementer reports 97 server tests, 51 web tests and a passing typecheck. No broader suite was rerun for this re-review.
