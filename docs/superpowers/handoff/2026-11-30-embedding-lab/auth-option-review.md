# Network token option review

Verdict: changes required for the initial frozen candidate. One blocking finding. The opt-out itself matches the approved design.

## Finding

**P2 — Keep the network data directory ownership and write-permission check when token protection is off.** `server/modellab/app.py:220` skips `Access` entirely when the flag is `0`, which also skips the existing check at `server/modellab/access.py:41–44`. `server/modellab/path_policy.py:22–49` preserves directory identity and rejects a linked leaf, but accepts a directory writable by another group or account. Opting out of credentials should still require the same safe directory, particularly because an unchanged inode does not constrain writes to its contents. Retain the descriptor-based check for the network data directory and leave all access-token operations skipped in this mode.

Reproduced on the frozen snapshot named in `/private/tmp/modellab-auth-candidate.json`. Create a disposable, current-user-owned data directory, set its mode to `0o775`, set `MODELLAB_NETWORK=1` and use a separate existing temporary shared root. The real `create_app(data_dir)` with `MODELLAB_REQUIRE_ACCESS_TOKEN=1` raised `unsafe_access_token`. With `MODELLAB_REQUIRE_ACCESS_TOKEN=0` it started, and in-process `TestClient` with a simulated network peer (`192.0.2.15`) received `200` from `/api/system`. A regression test can add both flags and modes `0o775` and `0o777`; the existing no-read/no-create test should remain green. Recheck that an already-linked data leaf is refused before any writes in either mode.

## Other review results

- The `Network` field defaults to true and the parser refuses malformed values. Network-off mode retains its local listener and route behaviour. A malformed setting reaches the launcher’s normal exit-code-2 configuration error path.
- Network mode still installs `AccessMiddleware` with the data binding in both modes. On allowed hosts and origins the off path skips credential checks but still verifies the binding before the reset middleware and routes. The path confinement and route-specific private acknowledgements, reset preview and confirmation, and optional `/v1` settings checks stay in place.
- In off mode `/api/access` returns an explicit `200` JSON result without cookie or cache storage. While on, the existing checked token, Bearer and cookie paths remain intact. The candidate does not create/read the token in off mode and resumes use of the original file after re-enabling.
- Startup and the remote-use guide describe the two modes. Redundant wording in the guide is editorial. Minor test isolation improvement if touching the fixture: have `server/tests/test_access.py:15` clear an inherited `MODELLAB_REQUIRE_ACCESS_TOKEN` so tests of the protected default also work in a shell configured for the owner deployment.

## Verification

- 69 passed in `tests/test_access.py tests/test_hosts.py` on the frozen candidate.
- 28 passed in `tests/test_dataset_privacy.py tests/test_container_config.py` on the frozen candidate.
- Mocking `LabServer.run` and using disposable data, verified the actual launcher's disabled message and missing token, first protected launch, repeated protected launch reusing the file without printing its secret, and malformed-setting exit code 2. Verified the local-only flag-0 system response and absent sign-in route/token.
- Scoped `git diff --check` passed. No repository edits, real listener, owner data or deployment were involved in the review.

## Correction 1 rereview

Verdict: approved. The directory check finding is resolved. No new findings in the correction.

`server/modellab/app.py:220–221` performs a directory-only check in network mode when token protection is off. `server/modellab/access.py:35–46` opens the same anchored path as the protected token loader, rejects a linked leaf, checks the effective owner and rejects group or world write permission. The check runs before the directory is bound or any service is constructed. It opens no credential file. The default protected path keeps its earlier check and credential handling, and local mode does not call the new check.

- 72 passed in `tests/test_access.py tests/test_hosts.py` on the frozen corrected candidate, including mode `0777`, `0770` and `0722` regressions and the existing no-read/no-create and token reuse test.
- Independently confirmed both flags reject the original temporary `0775` case and a linked data directory. Both physical directories remained empty. The actual launcher with its serve call mocked exited 2 with the expected directory diagnostic and never attempted to serve.
- Verified the corrected files match the frozen candidate by SHA-1 comparison and scoped `git diff --check` passed.

## Root release verification

Frozen corrected candidate:2747servertests passed,9skipped in289.61s;
1193webtests passed; TypeScript and production build passed. The first
restricted run was stopped after local fixture socket binding was denied;
the permitted local-server run above completed. No product changes were made
to address that test-environment restriction. Auth code is exactly the
independently approved correction; deployment uses the explicit owner flag0.
