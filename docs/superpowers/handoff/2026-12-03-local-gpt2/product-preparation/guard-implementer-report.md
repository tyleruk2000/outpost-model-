# Preparation-only predecessor guard extension

Scope: accept strict PrepareRequest job metadata while validating its server-owned opaque source_id. PrepareRequest has no source_id field; scan/admit still require request/source equality. No run.json support, no-child exception, root edits or native work is included.

The existing custody rule remains: only checked queued no-child preparation is safe; any actual child needs checked terminal evidence, and non-queued no-child work refuses.

RED: exact baseline guard + new preparation test: 1 failed, 53 passed. GREEN: narrow candidate guard + same tests: 54 passed. One pytest plugin rewrite warning, no native jobs. Driver verify.py binds the tested guard source explicitly, avoiding edits to either root or Task5b. Original Task5b prepare guard RED/GREEN logs also exist in its package directory.

Patch: prepare-guard.patch. Exact before/after/root-current/patch hashes: hashes.json. This component is ready for independent review, not independently accepted. Task5b full patch will need its preparation hunk omitted/rebased after this is integrated.
