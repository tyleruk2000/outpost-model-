# Explicit lightweight training-device check

The fixed helper performs only one selected-device FP32 calculation: multiply
[[1, 2], [3, 4]] by [2, -1], square the result and sum it. The observed result is
4.0. It opens no model, performs no optimisation and generates no text.

`chat_device_probe.check_training_device` reuses the accepted `NativeWorker`
lifetime supervisor, with a 600-second verification lifetime. This helper has
its own source lock, including the exact reused supervisor/protocol bytes. It
leaves the numerical worker source lock unchanged. The helper's read fence does
not include the model asset directory. MPS native allocator checks continue
until close and retain only current values, lifetime peak and count.

The function returns a validated historical `DeviceCheck` only after confirmed
reaping, dependency and asset-handle rechecks, and bounded evidence publication.
Its profile and session describe a completed check; they are not live execution
authority. Task 3 owns the explicit action, app-instance cache, invalidation,
queue admission, shutdown/reset cancellation and fresh model-open admission.
Pass a lab-owned `job_parent` for reset inventory and an immediate/nonblocking
cancellation callback. A passive GET must never invoke this function.

The digest-pinned `runtime/chat_tuning/numerical-history.json` records the
independently accepted authored CPU/MPS restart proof. It binds exact numerical
source, runtime, assets, recipe, platform, checkpoint file/tensor digests and
review provenance. No temporary pilot file is needed at runtime. A missing or
changed receipt is a refusal. Historical training proof implies no inference
readiness or performance on another device/platform.
