# Acceptance scaffold root review — changes required

Reviewed frozen patch4741358fe60cfb58a64336b7a2c1cd85124d8d3c891ac1bdf994f61052ef51cc, both files, real product request schemas, startup entry point, launch and checkpoint paths.

- P2: resolving the supplied virtual-environment Python symlink loses its environment. Actual probe: server/.venv/bin/python imports uvicorn and reports the venv prefix; resolved Homebrew3.15 executable exits1 with ModuleNotFoundError. Preserve the absolute invocation path without resolving the executable link. Exercise real empty disposable app startup/shutdown without models.
- P1: readiness accepts any200 sources response on the chosen port. During a bind conflict, the new process can briefly remain alive while the readiness GET reaches an unrelated lab. Subsequent dataset POST must not be possible before confirming exact disposable /api/system data_dir and local network mode; also confirm child remains alive. Add a foreign harmless listener regression. No owner listener was contacted.

Named checkpoint paths and strict request field names match current root. Tensor/manifest parity and saved-moment arithmetic are appropriately distinguished from independently measured gradients. Sampling and recorded exit claims preserve their limits. Real API scenarios, native fault/guard/resource evidence, browser evidence and independent numerical review remain outstanding; source freeze awaits separate storage correction. No full-size execution was authorised by this review.

## Fix1 independent re-review

Both findings resolved. The runner preserves the absolute virtual-environment invocation path, binds readiness and subsequent API calls to the exact private root/inodes, unchanged acceptance marker, still-live child and /api/system local data identity. The launch wrapper preserves normal Uvicorn shutdown but handles its final re-raised SIGTERM without parsing log text as safety evidence. Development executes before standard.

Root applied full patch8d4fdd19aae9f0619693a12f7361da25529d88770f63cbfce315b8277e63c109 and independently ran22checks in5.02s, including actual empty-app start/stop/fresh-process restart and harmless foreign-listener refusal (`/private/tmp/modellab-gpt2-acceptance-scaffold-reviewed.log`). No model job ran. Accepted at orchestration scope only; storage freeze and actual acceptance matrix still pending.
