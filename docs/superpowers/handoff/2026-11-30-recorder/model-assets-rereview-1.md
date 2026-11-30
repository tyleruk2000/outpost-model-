# Recorder model preparation, correction one

## Finding verdicts

1. **Staging cleanup could delete a replacement directory — ADDRESSED.** The host holds the validated staging directory open and clears recognised payloads relative to that descriptor. It retains the reusable directory and marker. The directory replacement fixture confirms that both the replacement's model files and its unrelated file survive. See `server/modellab/recorder/model_assets.py:287,340` and `server/tests/test_recorder_model_assets.py:311`.
2. **Interrupted publication could strand large files or prevent retry — ADDRESSED for the original interruption points.** The host records each private scratch copy's identity before copying bytes, saves the publication phase before linking, and settles pending staging when the shared model already verifies. An unbound initial directory can be left empty and retry can allocate a fresh claim. Child-process fixtures exit during initialisation, copying and tag publication and then exercise recovery. See `server/modellab/recorder/model_assets.py:103,267,328,518,529` and `server/tests/test_recorder_model_assets.py:261`.
3. **Cancellation could be acknowledged immediately before success — ADDRESSED.** Finalisation checks the cancellation event and closes cancellation admission under the service lock before the receipt write. The barriers exercise a 202 with cancelled settlement before finalisation and a 409 with successful settlement during receipt publication. See `server/modellab/recorder/service.py:471` and `server/tests/test_recorder_service.py:1150`.
4. **Returning from Downloads could replace the manual model choice — ADDRESSED.** The field restores its per-tab draft. The dark-theme browser fixture types a manual tag, starts the retry, follows the actual Downloads link, changes the fixture's operation to succeeded, returns by its task link and checks the selected model. The light-theme case checks autofill for an untouched field. See `web/src/features/recorder/RecorderSetup.tsx:42` and `e2e/recorder-model-assets.spec.ts:59`.
5. **Temporary free space was unclear — ADDRESSED.** The setup screen names the 523 MB download, about 1.1 GB of temporary model-drive space and separate space for the Docker image. See `web/src/features/recorder/RecorderSetup.tsx:63`.

## New breakage in the correction

1. **Important — a preserved custom tag can block every recorder operation after restart.** Publication saves its phase before checking the shared tag. If another local installer has claimed that tag, the publisher correctly preserves it. On startup, recovery then treats the conflicting shared tag as a cleanup failure. Every **Stop setup** repeats the same check, so even a user who chooses a different installed model cannot start a session. A focused temporary-files check with a publication record and a custom tag returned the same conflict from two successive recovery calls. After settling any owned container and copy, keep a shared-store conflict local to the model preparation job. Preserve the tag and staged data, and allow normal recorder operations to resume. See `server/modellab/recorder/model_assets.py:384,529` and the existing startup/admission handling at `server/modellab/recorder/service.py:169,407`.
2. **Important — losing an idle staging directory permanently breaks Check or restore.** The successful path deliberately leaves a small reusable directory. If the user moves or removes that directory, the next check always tries to reopen its recorded name, including when every shared model file still verifies. Two successive calls on a complete temporary model store both raised `FileNotFoundError`. An idle claim has no pending cleanup. Permit a verified local result when that staging directory is absent, and allocate a fresh private claim if a later restore needs one. Preserve any unrelated replacement. See `server/modellab/recorder/model_assets.py:340,518`.
3. **Minor — the runtime image has an ambiguous owner in the new teaching copy.** “Its official Linux image” immediately follows a sentence about Outpost. Name Ollama explicitly so beginners can tell which program Docker downloads. See `web/src/features/recorder/RecorderSetup.tsx:65`.

## Verification

All 20 package files matched the supplied hashes. The appended implementer report records 145 focused server passes and one opt-in skip, 38 web passes, a successful typecheck and both 390 px browser cases passing. The two additional filesystem checks above used temporary files and mocked Docker access. No suite, service or download was started for this review.

## Out-of-scope observations

None.

## Verdict

**Findings remain open.** The original findings are addressed. The two new Important findings need fixes for custom-tag recovery and a missing idle staging directory.
