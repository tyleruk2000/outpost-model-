# Teaching entry and context deployment

Live source `ef7a80c7a7bb33b9fbe08a9df35987d065fcca57`, PID 98763,
[home-network app](http://192.168.1.232:8321). The source and approved plan are
committed and pushed to main. The viewing token remains disabled for this owner
deployment; the separate coding-runner key remains private.

Guarded deployment verified the committed source against the built files,
checked idle jobs, backed up the owner data and restarted the existing service.
Rollback backup: `/private/tmp/modellab-owner-rollback-20261203-040825`.
All 316 file hashes and the exact owner file inventory were unchanged, including
a second comparison after the live browser review.

Read-only Chromium checked Import ZIP draft/focus/cancel, tokeniser choices and
Explore context at 1440 and 390 pixels in both themes. Every non-GET/HEAD request
and external origin was blocked. Four layout/theme combinations passed; zero
write attempts, external requests or page errors. See live-readings.json. Actual
creation, fitting and generated context evidence were tested separately against
a disposable server in release.md. No owner generation or training was run.
