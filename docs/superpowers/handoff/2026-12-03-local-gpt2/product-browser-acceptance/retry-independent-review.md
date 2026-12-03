# Browser retry custody independent review

Initial frozen helper SHA cb439f7c1aedf3b8991de4ee82f49844e8d6fb03c39847db4e6bb09696b4c505, private helper only. Read actual historical evidence without changes. Ran supplied15 tests plus independent signal-exit mutation;15 passed,1 failed. Log `/private/tmp/gpt2-browser-retry-independent.log`.

P2: prior_custody accepts any integer browser return code, including -9. Server sampler captures only server descendants; Playwright is a separate process group. A killed CLI may leave browsers behind, so its returned handle plus server subtree settlement does not establish browser cleanup. Require supported normal completed CLI outcomes (0/1), refuse signalled/abnormal exits. Probe `/private/tmp/test_gpt2_browser_retry_independent.py` reproduces by changing only copied browser-exit returncode to -9. Actual historical browser exit1 remains a legitimate failed-test result.

Other reviewed checks bind latest exact server sequence/exit PID to actual startup log and sampled process-creation identity, require exact sampled union, no remaining/unknown identities, actual prior flock receipt, matching source/marker/config, matching browser start/exit PID+command, no cleanup errors, unique matching browser receipt. Revalidation occurs under exclusive workspace lock. Future explicit server-start receipt is prospective only; no historical synthetic record introduced. Tests and evidence reads only; no browser/server/native launch, lock probing or backend changes.

Status: correction required before acceptance.

## Scoped correction acceptance

Accepted corrected helper SHA256 `5b637e4f0a481c983b522b70650a9aef8de14db7f48397c7157d2b612b02052e`. Exact integer Playwright return codes0/1 now required; signalled and other abnormal exits refuse. Independently reran final supplied cases plus original independent regression: **20 passed in 1.59s**. No remaining confirmed finding in this retry-custody delta. No production/native/browser/server execution performed.
