# Recorder model preparation, correction two

## Finding verdicts

1. **Custom tag blocked other recorder work after restart — ADDRESSED.** Recovery settles the owned container and private copy before checking the shared model. A conflicting shared tag leaves staging available for explicit retry. The regression exercises service startup, a second recovery and successful admission and completion of a different model's start operation using a fixture runtime. It checks the custom tag and staged partial bytes afterwards. See `server/modellab/recorder/model_assets.py:398,412` and `server/tests/test_recorder_model_assets.py:442`.
2. **Missing idle staging directory blocked Check or restore — ADDRESSED.** A verified shared model can finish its check without opening an idle directory. A restore can claim a fresh directory if the idle name is missing or its identity has changed. The fixture runs two checks and a subsequent restore for a missing directory, an unrelated directory and a symlink. It checks preservation of the unrelated file and moved directory. Active claims retain their ownership checks. See `server/modellab/recorder/model_assets.py:320,338` and `server/tests/test_recorder_model_assets.py:412`.
3. **Ambiguous runtime-image wording — ADDRESSED.** The setup screen names Ollama as the owner of the Linux image stored in Docker. See `web/src/features/recorder/RecorderSetup.tsx:65`.
4. **Threaded fork warnings in the crash tests — ADDRESSED.** Each crash boundary now runs in a fresh Python interpreter. The parent verifies the specific exit code, bounds its wait and closes the process handle. The implementer reports all 34 model-asset tests passed with two workers and deprecation warnings promoted to errors. See `server/tests/test_recorder_model_assets.py:260,303`.
5. **Model preparation source link missing from Guides — ADDRESSED.** The local source catalogue now includes the architecture guide's exact recorder module. The implementer reports 69 recorder, Guides and Downloads tests passed, including the catalogue check, followed by a successful typecheck. See `web/src/features/guides/guideAssets.ts:16` and `web/src/features/guides/catalogue.test.ts:75`.

## New breakage in the correction

None found in the fix diff. All 21 supplied file hashes matched. The implementer also reports 149 focused server tests passed with one opt-in Docker check skipped. The controller owns the full gates and real-model acceptance.

## Out-of-scope observations

None.

## Verdict

**All findings addressed, no new Critical or Important breakage.**
