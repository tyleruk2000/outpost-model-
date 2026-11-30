# Ollama store compatibility re-review

1. **Acceptance can certify the downgrade anchor as the model identity — addressed.** Preflight selects the native name first. On legacy fallback it checks the directory, version and SHA-256 before issuing a receipt. The new fixture rejects the curated anchor on its own, obtains the canonical digest after the native link appears, and obtains that same digest from a raw legacy manifest. See `scripts/recorder_acceptance/assets.py:214`, `scripts/recorder_acceptance/assets.py:240` and `server/tests/test_recorder_acceptance.py:398`.
2. **A recognised tag with a missing canonical blob reports a missing tag — addressed.** Only an empty result from the two tag lookups raises `_MissingTag`. A native link or legacy anchor requires a bounded read of the canonical blob, including when a regular native manifest is also present. Status reports a missing dependency as `incomplete`. All three fixture variants also remove both names and expect `missing`. See `server/modellab/recorder/model_assets.py:106`, `server/modellab/recorder/model_assets.py:118`, `server/modellab/recorder/model_assets.py:607` and `server/tests/test_recorder_model_assets.py:535`.

The short diff omitted tag selection and the existing error handlers. I checked the surrounding functions for two possible regressions, generic legacy selection and the treatment of invalid metadata. Two independent temporary-store probes passed. The fixture anchor under another version still produced a verified legacy receipt. A corrupt canonical blob beside a valid regular native manifest and curated anchor produced `conflict`. See `scripts/recorder_acceptance/assets.py:241` and `server/modellab/recorder/model_assets.py:120`. The implementer's four-file test run recorded 175 passes and one opt-in Docker skip in `model-assets-report.md:100`.

**New breakage in the fix diff — none found.**

**Out-of-scope observations — none.**

**Fix round approved.** Both findings are closed. Real publication and offline inference remain separate acceptance checks.
