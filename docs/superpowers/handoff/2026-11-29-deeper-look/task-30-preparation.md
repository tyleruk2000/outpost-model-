# Network-mode preparation — not implemented

Task 30 follows the Task 27 export experiment. Use its approved brief and the
owner's handoff. This note records current integration risks, not completed checks.

The existing outer Host/Origin middleware protects all routes, including static
files. Keep that ordering when adding access control; the access page's assets may
be public, but their Host/Origin checks still apply. Enumerate registered routes
and test the protected/public policy explicitly, including reset, storage locations,
benchmarks, downloads, streamed events, file responses and `/v1`.

Resolve client identity from the actual connection and the deliberately configured
proxy policy. Forwarded headers must not let a remote request acquire the
loopback exemption. Configuration is read outside the browser, once at startup.
Allowed source/archive/location paths need the same policy seam. Preserve the
prepared-folder safeguards described in `docs/downloads-and-tasks.md` when creating
or loading the token file; do not expose tokens in URLs, ordinary API responses,
errors or logs. Verify the stored file's ownership-sensitive properties rather than
assuming an existing path is trustworthy.

Coordinate access middleware with the reset gate: authentication must not be
bypassed while resetting, and an incomplete reset's fail-closed state must survive
normal access-page handling. Network mode must remain off by default. Container
binding in Task 31 is a separate explicit deployment configuration with loopback
host publishing, not an implicit reason to disable Host/Origin checks.

The actual non-loopback smoke test must use disposable data and a test token,
stop its server afterwards, and avoid printing the token into committed reports.
The existing local lab remains stopped, and Outpost remains read-only.

Existing open ticket lab-hny.42 records SIGTERM failing while an event-stream
client remains connected. Reproduce and correct in the network/event lifecycle
work so Task 31 can verify stop within ten seconds with a live client. That
ticket also bundles three separate Task 19 gaps (stop neuron build, return
validation text, per-layer firing-rate listing). Check their current state and
track them explicitly in the final deferred review; do not close the whole
ticket merely because shutdown is corrected.
